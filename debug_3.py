"""
Build _aug_index.json — Final version
Handles all naming patterns:
  CLASSNAME_01.jpg          ← blueprint crops
  CLASSNAME_v0_original.png ← v-series augments
  CLASSNAME_original.jpg    ← standard augments
  CLASSNAME_rot90.jpg       ← rotations
  CLASSNAME_shift_up.jpg    ← shifts
"""
import os, glob, re, json

AUG_FOLDER = 'augmented_db'

SPLIT = re.compile(
    r'_\d+$'               # _01, _02, _28 (blueprint crops)
    r'|_v\d+.*$'           # _v0, _v1_light, _v10_combined
    r'|_original.*$'       # _original
    r'|_rot\d+.*$'         # _rot90, _rot180
    r'|_rot_.*$'           # _rot_5, _rot_neg5
    r'|_shift_.*$'         # _shift_up, _shift_down
    r'|_flip.*$'           # _flip_h, _flip_v
    r'|_blur.*$'           # _blur
    r'|_noise.*$'          # _noise
    r'|_zoom.*$'           # _zoom_in, _zoom_out
    r'|_bright.*$'         # _bright
    r'|_contrast.*$'       # _contrast
    r'|_combined.*$'       # _combined
    r'|_light.*$'          # _light
    r'|_medium.*$'         # _medium
    r'|_heavy.*$'          # _heavy
    r'|_thin.*$'           # _thin
    r'|_thick.*$'          # _thick
    r'|_tilt.*$'           # _tilt
    r'|_sc\d+.*$'          # _sc05
    r'|_aug.*$',           # _aug
    re.IGNORECASE)

# Also fix short names to full DB names
SHORT_TO_FULL = {
    'DUPLEX_RECEPTACLE':
        'DUPLEX_RECEPTACLE_18_AFF_UNO',
    'GFCI_7_RECEPTACLE':
        'GFCI_7_GROUND_FAULT_INTERRUPTER_RECEPTACLE_18_AFF_UNO',
    'QUADRUPLEX_RECEPTACLE':
        'QUADRUPLEX_RECEPTACLE_7_18_AFF_UNO',
    'WALL_MOUNTED_SWITCH':
        'WALL_MOUNTED_SWITCH_LETTER_INDICATES_TYPE_SINGLE_POLE',
    'SAFETY_SWITCH_POLES':
        'SAFETY_SWITCH_POLES_NOTED_F_INDICATES_Ocd_07C_ONOtD',
    'WALL_MOUNT_JUNCTION_BOX':
        'WALL_MOUNT_JUNCTION_BOX___18_AFF_UNO_OR_CABINET_MOUNT_IUNCTION_Rox',
    'CEILING_MOUNTED_OCCUPANCY_SENSOR':
        'CEILING_MOUNTED_OCCUPANCYIDAYLIGHT_HARVESTING_SENSOR_SEE_LIGHTING_PLAN_E30_FOR_FURTHER_DESCRIPTION',
    'ILLUMINED_EXIT_SIGN__EMERGENCY':
        'ILLUMINED_EXIT_SIGN__EMERGENCY_LIGHT_COMBO_WALL__CEILING',
    'OPTIONALIUPS_RECEPTACLE':
        'OPTIONALIUPS_RECEPTACLE_18_AFF_UNO',
    'RECESSED_DOWNLIGHT_FIXTURE_':
        'RECESSED_DOWNLIGHT_FIXTURE_SOLID_FILL_INDICATES_NIGHT_L',
    'SPECIAL_PURPOSE_RECEPIACLE_':
        'SPECIAL_PURPOSE_RECEPIACLE__18_AFh_UNO_Lb_OUR_DcCcDTACCCi_Doin_D_connCCTiON_7_OinnCD_cuidniCUcD',
}

imgs = (glob.glob(os.path.join(AUG_FOLDER, '*.jpg')) +
        glob.glob(os.path.join(AUG_FOLDER, '*.png')))

# Skip double extension files
clean = []
for p in imgs:
    stem = os.path.splitext(os.path.basename(p))[0]
    if stem.endswith('.jpg') or stem.endswith('.png'):
        print(f"Skipping double-ext: {os.path.basename(p)}")
        continue
    clean.append(p)

index = {}
for p in sorted(clean):
    fname = os.path.basename(p)
    stem  = os.path.splitext(fname)[0]

    # Remove augmentation suffix
    cls = SPLIT.sub('', stem).strip('_').replace('-', '_')

    # Map short names to full DB names
    cls = SHORT_TO_FULL.get(cls, cls)

    index.setdefault(cls, []).append(fname)

print(f"Total images : {len(clean)}")
print(f"Classes found: {len(index)}")
print(f"\nAll classes:")
for cls, fnames in sorted(index.items()):
    bp = sum(1 for f in fnames
             if re.search(r'_\d+\.(jpg|png)$', f))
    aug = len(fnames) - bp
    print(f"  {len(fnames):>3} imgs "
          f"({aug} aug + {bp} blueprint)  "
          f"{cls[:55]}")

out = os.path.join(AUG_FOLDER, '_aug_index.json')
with open(out, 'w') as f:
    json.dump(index, f, indent=2)
print(f"\nSaved: {out}")
print(f"\nNext steps:")
print(f"  1. python finetune_script.py  ← sahi classes se train")
print(f"  2. rmdir /s /q embeddings_cache")
print(f"  3. python qto_no_mapping.py")