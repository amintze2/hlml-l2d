"""Step 8: embed every comment once with the frozen sentence encoder."""
import numpy as np
import pandas as pd
import torch

from common import OUT, base_parser, digest, is_done, load_config, mark_done


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config()["embed"]
    comments = pd.read_parquet(OUT / "comments.parquet", columns=["comment_id", "text"])
    key = digest(cfg["model"], comments)
    files = [OUT / "embeddings.npy", OUT / "embedding_ids.npy"]
    if not args.force and is_done("embed", key, *files):
        print("embed: cached"); return
    from sentence_transformers import SentenceTransformer
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    E = SentenceTransformer(cfg["model"], device=dev).encode(
        comments["text"].tolist(), batch_size=cfg["batch_size"], normalize_embeddings=True,
        show_progress_bar=False, convert_to_numpy=True)
    assert np.isfinite(E).all() and np.allclose(np.linalg.norm(E, axis=1), 1, atol=1e-3)
    np.save(files[0], E.astype(np.float32)); np.save(files[1], comments["comment_id"].values)
    mark_done("embed", key)
    print("embedded", E.shape, "on", dev)


if __name__ == "__main__":
    main()
