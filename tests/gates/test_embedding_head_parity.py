"""Parity gate: v5 KASInput/KASHead with the lab2048 codec == lab week2 KASInput/KASHead (eval mode, same weights)."""
import os, sys, numpy as np, torch
sys.path.insert(0, os.path.expandvars("$V5_ROOT")); sys.path.insert(0, os.path.expandvars("$V5_LAB/repo_val/teams/05-architecture/harness"))
from week2.kas_v2 import KASCodec as LabCodec, KASInput as LabInput, KASHead as LabHead
from v5.model.embedding_head import KASCodec, KASInput, KASHead
tab = np.load(os.path.expandvars("$V5_LAB/inputs/raw_table_P32.npz"), allow_pickle=False)
rows = torch.from_numpy(tab["bytes"].copy()); lens = torch.from_numpy(tab["lengths"].astype("int64")); V = len(rows); W = 128
lab = LabCodec(); mine = KASCodec(lab.G, lab.Phi)
torch.manual_seed(1)
li, lh = LabInput(rows, lens, W, lab), LabHead(rows, lens, W, lab)
mi, mh = KASInput(rows, lens, W, mine), KASHead(rows, lens, W, mine)
mi.load_state_dict(li.state_dict()); mh.load_state_dict(lh.state_dict(), strict=True)
li.eval(); lh.eval(); mi.eval(); mh.eval()
ids = torch.randint(0, V, (4, 33)); h = torch.randn(40, W)
e = float((li(ids) - mi(ids)).abs().max()); l = float((lh(h) - mh(h)).abs().max())
print("V", V, "codec D", mine.D, "input maxdiff", e, "head maxdiff", l, "bitwise input", bool(torch.equal(li(ids), mi(ids))), "bitwise head", bool(torch.equal(lh(h), mh(h))))
print("PARITY_PASS" if e < 1e-6 and l < 1e-5 else "PARITY_FAIL")


def test_parity():         # review R-T12: see test_embedding_head.py (needs the lab repo: week2.kas_v2 and $V5_LAB/inputs/raw_table_P32.npz, NOT in this repo)
    assert e < 1e-6 and l < 1e-5, (e, l)


if __name__ == "__main__":
    sys.exit(0 if e < 1e-6 and l < 1e-5 else 1)
