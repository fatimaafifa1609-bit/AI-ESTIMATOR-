"""
QTO Engine - No Mapping Version
Approach:
  1. YOLO crop aata hai
  2. DINOv2 embed karo
  3. FAISS se SARI classes mein best match dhundo
  4. Jo best match mile us class ka naam do
  5. Score low hai → reject (noise/text/false positive)

No mapping needed — model khud symbol identify karta hai
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json, glob, cv2, csv, re
import numpy as np
from PIL import Image
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import transforms
import faiss

CFG = {
    'json_file':         'raw_detections.json',
    'image_folder':      r'C:\Users\Yolo1\PDF-Extract-Kit\assets\demo\converted_images',
    'aug_folder':        'augmented_db',
    'finetuned_weights': 'dinov_10_finetuned.pth',
    'upscaled_folder':   'upscaled_crops',
    'results_folder':    'matching_results',
    'annotated_folder':  'annotated_output',
    'cache_folder':      'embeddings_cache',
    'target_size':       64,
    'context_margin':    10,
    'top_k':             5,

    # Ek hi threshold — score >= yeh → verified
    # Text/noise ka score bahut low hoga → reject
    'sim_threshold':     0.55,
    'low_threshold':     0.38,
}
for d in ['upscaled_folder','results_folder',
          'annotated_folder','cache_folder']:
    os.makedirs(CFG[d], exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"QTO Engine - No Mapping")
print(f"  Device    : {device}")
print(f"  Threshold : {CFG['sim_threshold']}\n")

# ══════════════════════════════════════════════════════════
#  PRE-FILTER
# ══════════════════════════════════════════════════════════
class PreFilter:
    def check(self, crop):
        h, w = crop.shape[:2]
        if w < 12 or h < 12:   return False, "TOO_SMALL"
        if w > 500 or h > 500: return False, "TOO_LARGE"
        asp = w / max(h, 1)
        if asp > 4.0:  return False, "TOO_WIDE"
        if asp < 0.25: return False, "TOO_TALL"
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) \
               if len(crop.shape) == 3 else crop
        _, b = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(b) < 127: b = cv2.bitwise_not(b)
        dark = np.sum(gray < 128) / (h * w)
        if dark < 0.02: return False, "BLANK"
        if dark > 0.75: return False, "SOLID_BLOB"
        rd = np.sum(b == 0, axis=1)
        td = max(np.sum(b == 0), 1)
        if np.max(rd) / td > 0.85: return False, "SINGLE_LINE"
        n, _, stats, _ = cv2.connectedComponentsWithStats(
            cv2.bitwise_not(b))
        nc = max(0, n - 1)
        if nc > 0:
            areas = stats[1:, cv2.CC_STAT_AREA]
            tiny  = int(np.sum(areas < 8))
            if tiny > 8 and tiny / max(nc, 1) > 0.6:
                return False, "NOISY"
        return True, "OK"

# ══════════════════════════════════════════════════════════
#  MULTI-VARIANT UPSCALER
# ══════════════════════════════════════════════════════════
class MultiVariantUpscaler:
    def __init__(self, sz=64):
        self.sz = sz
        self.k  = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2, 2))

    def best_variant(self, img_bgr, embedder, fidx):
        """
        No DB class needed — try all variants,
        return best overall FAISS score
        """
        variants = {
            'gray':   self._gray(img_bgr),
            'binary': self._binary(img_bgr),
            'clahe':  self._clahe(img_bgr),
        }
        best_img   = None
        best_score = -1.0
        best_name  = 'gray'
        best_cls   = None

        for name, img in variants.items():
            emb     = embedder.embed(img)
            matches = fidx.search(emb, top_k=1)
            if matches:
                score = matches[0][0]
                cls   = matches[0][1]
                if score > best_score:
                    best_score = score
                    best_img   = img
                    best_name  = name
                    best_cls   = cls

        return best_img, best_score, best_name, best_cls

    def _tight(self, gray, m=2):
        _, mask = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(mask) < 127:
            mask = cv2.bitwise_not(mask)
        coords = cv2.findNonZero(cv2.bitwise_not(mask))
        if coords is None: return None
        x, y, w, h = cv2.boundingRect(coords)
        if w < 3 or h < 3: return None
        ih, iw = gray.shape
        t = gray[max(0,y-m):min(ih,y+h+m),
                 max(0,x-m):min(iw,x+w+m)]
        return t if t.shape[0] >= 3 \
               and t.shape[1] >= 3 else None

    def _place(self, tight, fp):
        sz = self.sz
        sym = int(sz * fp)
        th, tw = tight.shape
        sc = sym / max(th, tw)
        nh, nw = int(th * sc), int(tw * sc)
        interp = cv2.INTER_AREA if sc < 1 \
                 else cv2.INTER_LANCZOS4
        r = cv2.resize(tight, (nw, nh), interpolation=interp)
        c = np.ones((sz, sz), np.uint8) * 255
        yo, xo = (sz-nh)//2, (sz-nw)//2
        c[yo:yo+nh, xo:xo+nw] = r
        return c

    def _gray(self, img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) \
            if len(img.shape)==3 else img.copy()
        enh = cv2.createCLAHE(
            clipLimit=2.0, tileGridSize=(4,4)).apply(g)
        t = self._tight(enh)
        if t is None: return self._blank()
        return cv2.cvtColor(
            self._place(t, 0.70), cv2.COLOR_GRAY2BGR)

    def _binary(self, img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) \
            if len(img.shape)==3 else img.copy()
        _, b = cv2.threshold(
            g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if np.mean(b) < 127: b = cv2.bitwise_not(b)
        t = self._tight(b)
        if t is None: return self._blank()
        c   = self._place(t, 0.70)
        inv = cv2.dilate(
            cv2.bitwise_not(c), self.k, iterations=1)
        return cv2.cvtColor(
            cv2.bitwise_not(inv), cv2.COLOR_GRAY2BGR)

    def _clahe(self, img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) \
            if len(img.shape)==3 else img.copy()
        enh = cv2.createCLAHE(
            clipLimit=4.0, tileGridSize=(2,2)).apply(g)
        t = self._tight(enh)
        if t is None: return self._blank()
        return cv2.cvtColor(
            self._place(t, 0.85), cv2.COLOR_GRAY2BGR)

    def _blank(self):
        return np.ones(
            (self.sz, self.sz, 3), np.uint8) * 255

# ══════════════════════════════════════════════════════════
#  DINOv2
# ══════════════════════════════════════════════════════════
class DINOv2WithHead(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            self.backbone = torch.hub.load(
                'facebookresearch/dinov2',
                'dinov2_vits14', verbose=False)
        except:
            import timm
            self.backbone = timm.create_model(
                'vit_small_patch14_dinov2.lvd142m',
                pretrained=False)
        self.proj = nn.Sequential(
            nn.Linear(384, 256), nn.GELU(),
            nn.Linear(256, 128))

    def forward(self, x):
        try:
            feat = self.backbone(x)
            if isinstance(feat, dict):
                feat = feat.get('x_norm_clstoken',
                                list(feat.values())[0])
        except:
            feat = self.backbone.forward_features(x)
            if isinstance(feat, dict):
                feat = feat.get('x_norm_clstoken',
                       feat.get('cls_token',
                       list(feat.values())[0]))
            if len(feat.shape) == 3:
                feat = feat[:, 0, :]
        return F.normalize(self.proj(feat), dim=-1)


class Embedder:
    def __init__(self, wp):
        self.model = DINOv2WithHead().to(device)
        ckpt  = torch.load(wp, map_location=device)
        self.model.load_state_dict(
            ckpt.get('model_state_dict', ckpt), strict=True)
        self.model.eval()
        self.tf = transforms.Compose([
            transforms.Resize(
                (224, 224),
                interpolation=\
                    transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]),
        ])
        print("DINOv2 loaded")

    @torch.no_grad()
    def embed(self, img):
        if isinstance(img, np.ndarray):
            img = Image.fromarray(
                cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        t = self.tf(img.convert('RGB'))\
              .unsqueeze(0).to(device)
        return self.model(t).cpu().numpy()[0]

# ══════════════════════════════════════════════════════════
#  FAISS
# ══════════════════════════════════════════════════════════
class FAISSIndex:
    def __init__(self, embedder, aug_folder, cache_folder):
        self.embedder     = embedder
        self.aug_folder   = aug_folder
        self.cache_folder = cache_folder
        self.dim          = 128
        self.index        = faiss.IndexFlatIP(self.dim)
        self.id_to_cls    = []
        self.cls_to_ids   = {}
        self.n_vectors    = 0

    def build(self, force=False):
        ci = os.path.join(self.cache_folder, 'faiss.index')
        cm = os.path.join(
            self.cache_folder, 'faiss_meta.json')
        if os.path.exists(ci) and os.path.exists(cm) \
                and not force:
            print("Loading FAISS cache...")
            self.index = faiss.read_index(ci)
            with open(cm) as f:
                meta = json.load(f)
            self.id_to_cls  = meta['id_to_cls']
            self.cls_to_ids = meta['cls_to_ids']
            self.n_vectors  = self.index.ntotal
            print(f"FAISS: {self.n_vectors}v | "
                  f"{len(self.cls_to_ids)}cls")
            return
        print("Building FAISS index...")
        SPLIT = re.compile(
            r'_(original|rot\d+|tilt|flip|thick|thin|blur|'
            r'sc\d+|sh|sn|flip_h|flip_v|rot45|thick\d|'
            r'blur_[sm]|sh_[rd]|snx).*$', re.IGNORECASE)
        idx_p = os.path.join(
            self.aug_folder, '_aug_index.json')
        if os.path.exists(idx_p):
            with open(idx_p) as f: ai = json.load(f)
        else:
            ai   = {}
            imgs = (glob.glob(os.path.join(
                        self.aug_folder,'*.jpg')) +
                    glob.glob(os.path.join(
                        self.aug_folder,'*.png')))
            for p in sorted(imgs):
                stem = os.path.splitext(
                    os.path.basename(p))[0]
                cls  = SPLIT.sub('', stem).strip('_')
                ai.setdefault(cls, []).append(
                    os.path.basename(p))
        all_embs = []
        done = 0
        total = sum(len(v) for v in ai.values())
        for cls_name, fnames in sorted(ai.items()):
            self.cls_to_ids[cls_name] = []
            for fname in fnames:
                img = cv2.imread(os.path.join(
                    self.aug_folder, fname))
                if img is None: continue
                emb = self.embedder.embed(img)
                all_embs.append(emb.astype(np.float32))
                self.cls_to_ids[cls_name].append(
                    self.n_vectors)
                self.id_to_cls.append(cls_name)
                self.n_vectors += 1
                done += 1
                if done % 100 == 0:
                    print(f"   {done}/{total}")
        if all_embs:
            v = np.vstack(all_embs).astype(np.float32)
            faiss.normalize_L2(v)
            self.index.add(v)
        faiss.write_index(self.index, ci)
        with open(cm, 'w') as f:
            json.dump({'id_to_cls':  self.id_to_cls,
                       'cls_to_ids': self.cls_to_ids}, f)
        print(f"FAISS built: {self.n_vectors} vectors")

    def search(self, qemb, top_k=5):
        q = qemb.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(q)
        k = min(top_k * 4, self.n_vectors)
        sims, ids = self.index.search(q, k)
        cs = {}
        for sim, idx in zip(sims[0], ids[0]):
            if idx < 0: continue
            cls = self.id_to_cls[idx]
            cs.setdefault(cls, []).append(float(sim))
        res = []
        for cls, sc in cs.items():
            sc.sort(reverse=True)
            res.append((
                0.7*sc[0] + 0.3*np.mean(sc[:3]), cls))
        res.sort(reverse=True)
        return res[:top_k]

# ══════════════════════════════════════════════════════════
#  CONTACT SHEET
# ══════════════════════════════════════════════════════════
PANEL_W, PANEL_H = 131, 80

def make_panel(raw, up, yolo_lbl, matched_cls,
               score, status, var=''):
    rr = cv2.resize(raw,(64,64),interpolation=cv2.INTER_AREA)
    ur = cv2.resize(up, (64,64),interpolation=cv2.INTER_AREA)
    if len(rr.shape)==2:
        rr=cv2.cvtColor(rr,cv2.COLOR_GRAY2BGR)
    if len(ur.shape)==2:
        ur=cv2.cvtColor(ur,cv2.COLOR_GRAY2BGR)
    sep = np.ones((64,3,3),np.uint8)*150
    row = np.hstack([rr,sep,ur])
    bar = np.zeros((16,PANEL_W,3),np.uint8)
    c   = ((0,200,0)   if status=='verified'  else
           (0,165,255) if status=='low_conf'  else
           (0,0,200))
    # Show matched DB class (not YOLO label)
    cv2.putText(bar,
                f"{matched_cls[:16]} {score:.2f}",
                (2,12),
                cv2.FONT_HERSHEY_SIMPLEX,0.24,c,1)
    p = np.vstack([bar,row])
    if p.shape[:2]!=(PANEL_H,PANEL_W):
        p=cv2.resize(p,(PANEL_W,PANEL_H),
                     interpolation=cv2.INTER_NEAREST)
    return p

def build_sheet(panels, cols=6):
    if not panels: return None
    blank=np.ones((PANEL_H,PANEL_W,3),np.uint8)*200
    while len(panels)%cols!=0:
        panels.append(blank.copy())
    gc=np.ones((PANEL_H,2,3),np.uint8)*150
    rows=[]
    for i in range(0,len(panels),cols):
        parts=[]
        for ci,p in enumerate(panels[i:i+cols]):
            if p.shape[:2]!=(PANEL_H,PANEL_W):
                p=cv2.resize(p,(PANEL_W,PANEL_H),
                             interpolation=cv2.INTER_NEAREST)
            parts.append(p)
            if ci<cols-1: parts.append(gc.copy())
        rows.append(np.hstack(parts))
    tw=rows[0].shape[1]
    gr=np.ones((2,tw,3),np.uint8)*150
    out=[]
    for ri,row in enumerate(rows):
        out.append(row)
        if ri<len(rows)-1: out.append(gr.copy())
    return np.vstack(out)

# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════
def run():
    filt     = PreFilter()
    upscaler = MultiVariantUpscaler(CFG['target_size'])
    embedder = Embedder(CFG['finetuned_weights'])
    fidx     = FAISSIndex(
        embedder, CFG['aug_folder'], CFG['cache_folder'])
    fidx.build()

    with open(CFG['json_file']) as f:
        all_data = json.load(f)

    final_results = []
    csv_rows      = []
    all_panels    = []
    total = {'verified':0,'low_conf':0,
             'rejected':0,'filtered':0}
    filter_reasons = {}
    variant_wins   = {}

    THR     = CFG['sim_threshold']
    THR_LOW = CFG['low_threshold']

    for item in all_data:
        img_name = item['image_name']
        img_cv   = None
        for ext in ['','.jpg','.JPG','.png','.PNG']:
            base = os.path.splitext(img_name)[0]
            p    = os.path.join(
                CFG['image_folder'],
                base+ext if ext else img_name)
            if os.path.exists(p):
                img_cv=cv2.imread(p); break
        if img_cv is None:
            print(f"Not found: {img_name}"); continue

        ih,iw = img_cv.shape[:2]
        sx = iw/item['image_width']
        sy = ih/item['image_height']
        vis=img_cv.copy(); M=CFG['context_margin']
        img_counts={}

        print(f"\n{'='*55}")
        print(f"{img_name} | {len(item['detections'])} dets")

        for det in item['detections']:
            cx=det['x']*sx; cy=det['y']*sy
            bw=det['w']*sx; bh=det['h']*sy
            yolo_label=det.get('class','?')
            conf=det.get('confidence',
                 det.get('conf',det.get('score',1.0)))

            x1=int(max(0,cx-bw/2)); y1=int(max(0,cy-bh/2))
            x2=int(min(iw,cx+bw/2)); y2=int(min(ih,cy+bh/2))
            if x2<=x1 or y2<=y1: continue

            crop=img_cv[max(0,y1-M):min(ih,y2+M),
                        max(0,x1-M):min(iw,x2+M)]
            if crop.size==0: continue

            # Pre-filter
            passed,reason=filt.check(crop)
            if not passed:
                total['filtered']+=1
                short=reason.split('(')[0].strip()
                filter_reasons[short]=\
                    filter_reasons.get(short,0)+1
                cv2.rectangle(
                    vis,(x1,y1),(x2,y2),(80,80,80),1)
                continue

            cname=(f"{os.path.splitext(img_name)[0]}"
                   f"_{int(cx)}_{int(cy)}")

            # ── CORE: No mapping — FAISS finds best class ──
            best_img, best_score, best_var, matched_cls = \
                upscaler.best_variant(crop, embedder, fidx)

            variant_wins[best_var]=\
                variant_wins.get(best_var,0)+1

            cv2.imwrite(os.path.join(
                CFG['upscaled_folder'],
                f"{cname}.jpg"), best_img)

            # Decision based on score only
            if best_score >= THR:
                final_label = matched_cls
                status      = 'verified'
                color       = (0,220,0)
                total['verified']+=1
                renamed = yolo_label.lower().replace(
                    ' ','_') != matched_cls.lower()
                tag = "RENAMED" if renamed else "VERIFIED"
                print(f"   V[{tag}] '{yolo_label}'"
                      f" → '{matched_cls}'"
                      f" ({best_score:.3f})")
            elif best_score >= THR_LOW:
                final_label = matched_cls
                status      = 'low_conf'
                color       = (0,165,255)
                total['low_conf']+=1
                print(f"   L '{yolo_label}'"
                      f" → '{matched_cls}'"
                      f" ({best_score:.3f})")
            else:
                # Low score = text/noise/false positive
                final_label = 'REJECTED'
                status      = 'rejected'
                color       = (0,0,180)
                total['rejected']+=1
                print(f"   R '{yolo_label}'"
                      f" {best_score:.3f}"
                      f" (noise/no match)")

            res={
                'crop_id':      cname,
                'image_name':   img_name,
                'yolo_label':   yolo_label,
                'matched_class':matched_cls,
                'final_label':  final_label,
                'status':       status,
                'best_score':   round(best_score,4),
                'variant_used': best_var,
                'bbox':         [x1,y1,x2,y2],
                'yolo_conf':    conf,
            }
            final_results.append(res)
            with open(os.path.join(
                    CFG['results_folder'],
                    f"{cname}.json"),'w') as f:
                json.dump(res,f,indent=2)

            if final_label!='REJECTED':
                cv2.rectangle(
                    vis,(x1,y1),(x2,y2),color,2)
                lbl=f"{matched_cls[:14]} {best_score:.2f}"
                (tw,th),_=cv2.getTextSize(
                    lbl,cv2.FONT_HERSHEY_SIMPLEX,0.38,1)
                cv2.rectangle(vis,
                    (x1,max(y1-th-6,0)),
                    (x1+tw+4,max(y1-1,th+5)),
                    color,-1)
                cv2.putText(vis,lbl,
                    (x1+2,max(y1-3,th+3)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,(0,0,0),1)
                img_counts[final_label]=\
                    img_counts.get(final_label,0)+1
            else:
                cv2.rectangle(
                    vis,(x1,y1),(x2,y2),(0,0,130),1)

            all_panels.append(make_panel(
                crop,best_img,yolo_label,
                matched_cls or 'NO_MATCH',
                best_score,status,best_var))

        vn=sum(1 for r in final_results
               if r['image_name']==img_name
               and r['status']=='verified')
        lc=sum(1 for r in final_results
               if r['image_name']==img_name
               and r['status']=='low_conf')
        rj=sum(1 for r in final_results
               if r['image_name']==img_name
               and r['status']=='rejected')

        box=np.zeros((110,320,3),np.uint8)
        cv2.putText(box,f"Verified:{vn}",
                    (8,25),cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,(0,220,0),2)
        cv2.putText(box,f"Low-conf:{lc}",
                    (8,50),cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,(0,165,255),2)
        cv2.putText(box,f"Rejected:{rj}",
                    (8,75),cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,(0,0,200),2)
        cv2.putText(box,f"Filtered:{total['filtered']}",
                    (8,100),cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,(120,120,120),2)
        vis[:110,:320]=box

        cv2.imwrite(os.path.join(
            CFG['annotated_folder'],
            f"ann_{img_name}"),vis)
        print(f"   V{vn} L{lc} R{rj}")

        for sym,cnt in img_counts.items():
            csv_rows.append({
                'Image':  img_name,
                'Symbol': sym,
                'Count':  cnt})

    sheet=build_sheet(all_panels,cols=6)
    if sheet is not None:
        cv2.imwrite('contact_sheet.jpg',sheet)

    with open(os.path.join(
            CFG['results_folder'],'summary.json'),'w') as f:
        json.dump(final_results,f,indent=2)

    with open('quantity_takeoff_final.csv','w',
              newline='',encoding='utf-8') as f:
        w=csv.DictWriter(
            f,fieldnames=['Image','Symbol','Count'])
        w.writeheader(); w.writerows(csv_rows)

    print(f"\n{'='*55}")
    print(f"QTO COMPLETE (No Mapping)")
    print(f"  Verified : {total['verified']}")
    print(f"  Low-conf : {total['low_conf']}")
    print(f"  Rejected : {total['rejected']}")
    print(f"  Filtered : {total['filtered']}")
    print(f"  Variants : {variant_wins}")
    if filter_reasons:
        print(f"  Filters  : {filter_reasons}")
    print(f"{'='*55}")
    print(f"contact_sheet.jpg | quantity_takeoff_final.csv")

if __name__=='__main__':
    try:
        import faiss
        print(f"FAISS {faiss.__version__}\n")
    except ImportError:
        print("pip install faiss-cpu"); exit(1)
    run()