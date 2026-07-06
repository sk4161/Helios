import glob, os, numpy as np, torch, torch.nn.functional as F
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from video_reader import PyVideoReader
from transformers import AutoVideoProcessor, VJEPA2Model

mid = "facebook/vjepa2-vitl-fpc64-256"
proc = AutoVideoProcessor.from_pretrained(mid)
model = VJEPA2Model.from_pretrained(mid, torch_dtype=torch.float32).to("cuda").eval()


@torch.inference_mode()
def emb(p):
    b = PyVideoReader(p, threads=0).decode(); T = b.shape[0]
    idx = np.linspace(0, T - 1, 64).round().astype(int)
    inp = proc(list(b[idx]), return_tensors="pt")
    o = model(pixel_values_videos=inp["pixel_values_videos"].to("cuda"))
    return F.normalize(o.last_hidden_state.mean(1).squeeze(0).float(), dim=-1)


for tag, d in [("PROG_48_12_4", "output_helios/pp_motion_48_12_4"),
               ("NAIVE64", "output_helios/selmot_pp_pool64")]:
    ps = sorted(glob.glob(f"{d}/rank*.mp4"))
    E = torch.stack([emb(p) for p in ps])
    C = (E @ E.T).cpu().numpy()
    print(f"\n=== {tag}: {[p.split('/')[-1] for p in ps]} ===")
    for r in C:
        print("  ", ["%.3f" % x for x in r])
    iu = np.triu_indices(len(ps), 1)
    print("pairwise(1-cos):", ["%.4f" % (1 - C[i, j]) for i, j in zip(*iu)],
          "mean=%.4f" % (1 - C[iu]).mean())
