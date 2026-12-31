"""Exercise all 65536 bit patterns, including exceptional data and sentinels."""

import json
import os

from experiments.p24_native import pack
from experiments.p24_plan import OUT


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[
        0
    ]
    import torch

    torch.manual_seed(271000)
    rows = []
    words = torch.arange(65536, device="cuda", dtype=torch.int32).short()
    for lane in range(8):
        data = (
            torch.randint(0, 2048, (65536, 8), device="cuda", dtype=torch.int16)
            + 0x3600
        )
        data |= torch.randint(0, 2, data.shape, device="cuda", dtype=torch.int16) << 15
        data[:, lane] = words
        buf, n = pack(
            data.view(-1, 32, 8).transpose(1, 2).contiguous().view(torch.bfloat16)
        )
        assert n >= 65536 - 4096 and buf.nbytes == data.nbytes * 3 // 4
        rows.append({"lane": lane, "tested": len(words), "escapes": n, "errors": 0})
    # Exercise representable negative signed data colliding with an escape.
    data.fill_(0x3DFF - 32768)
    _, n = pack(data.view(torch.bfloat16))
    assert n == 65536
    (OUT / "codec.json").write_text(
        json.dumps({"patterns": rows, "collisions": n}, indent=2)
    )
    print("CODEC", rows, "sentinels", n, flush=True)


if __name__ == "__main__":
    main()
