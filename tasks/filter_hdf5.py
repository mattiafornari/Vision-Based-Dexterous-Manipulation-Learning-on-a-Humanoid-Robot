import h5py
from PIL import Image
import os

# --- CONFIG ---
INPUT_HDF5 = "/home/alberto/Desktop/workspace/isaaclab/datasets/seed_demos_mimic_new_rsi_def/seed_demos_20260803_095439.hdf5"
OUTPUT_HDF5 = "/home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/dataset_rsi/seed_demos_FILTERED.hdf5"
GIF_DIR = "/home/alberto/Isaac-PickPlace-G1-InspireFTP-FixedBaseUpperBodyIK-Abs-v0-demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/source/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/Isaac_PickPlace_G1_InspireFTP_FixedBaseUpperBodyIK_Abs_v0_demo/tasks/pickplace/dataset_rsi/gif_preview"
os.makedirs(GIF_DIR, exist_ok=True)

# 1. Genera le GIF per visione manuale
"""with h5py.File(INPUT_HDF5, 'r') as f:
    for demo_key in f['data']:
        rgb = f[f'data/{demo_key}/obs/rgb']
        # Prendi 1 frame ogni 3 per leggerezza
        frames = [Image.fromarray(rgb[i]) for i in range(0, rgb.shape[0], 3)]
        gif_path = os.path.join(GIF_DIR, f"{demo_key}.gif")
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=60, loop=0)
"""
# 2. QUI: Apri la cartella GIF_DIR, guarda le GIF e scrivi manualmente le demo valide!
# Esempio: VALID_DEMOS = ["demo_0", "demo_3", "demo_7"]
VALID_DEMOS = ["demo_0", "demo_12", "demo_14", "demo_35", "demo_36", "demo_44"] # <-- INSERISCI QUI LE DEMO BUONE DOPO AVER VISTO LE GIF

# 3. Crea l'HDF5 filtrato con solo le demo selezionate
if VALID_DEMOS:
    with h5py.File(INPUT_HDF5, 'r') as fin, h5py.File(OUTPUT_HDF5, 'w') as fout:
        fin.copy('metadata', fout)
        fout.create_group('data')
        
        for demo_key in VALID_DEMOS:
            fin.copy(f'data/{demo_key}', fout['data'])
            
        fout['data'].attrs['env_args'] = fin['data'].attrs['env_args']
        fout['metadata'].attrs['num_demos'] = len(VALID_DEMOS)
    print(f"✓ Salvato {OUTPUT_HDF5} con {len(VALID_DEMOS)} demo valide.")
else:
    print("Nessuna demo selezionata in VALID_DEMOS. Salta il filtering.")