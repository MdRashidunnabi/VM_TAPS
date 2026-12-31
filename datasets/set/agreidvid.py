import re
from pathlib import Path
from types import SimpleNamespace


class AGReIDVid:
    cases = {"case1": "case1_aerial_to_ground", "case2": "case2_ground_to_aerial"}

    def __init__(self, cfg, root=None, min_seq_len=0):
        self.cfg = cfg
        self.root = Path(root or cfg.DATASETS.ROOT_DIR).expanduser()
        case = cfg.DATASETS.EVAL_CASE
        if case not in self.cases:
            raise ValueError(f"Unknown evaluation case {case!r}. Choose case1 or case2.")
        split_root = self.root
        if cfg.DATASETS.SUBSET not in ("all", "", "../data"):
            split_root = split_root / cfg.DATASETS.SUBSET
        self.train_dir = self.root / "train"
        self.query_dir = split_root / self.cases[case] / "query"
        self.gallery_dir = split_root / self.cases[case] / "gallery"
        self.train = self._read_tracklets(self.train_dir, min_seq_len)
        self.query = self._read_tracklets(self.query_dir, min_seq_len)
        self.gallery = self._read_tracklets(self.gallery_dir, min_seq_len)

        train_ids = sorted({pid for _, pid, _, _ in self.train})
        labels = {pid: index for index, pid in enumerate(train_ids)}
        self.train = [(paths, labels[pid], cam, view) for paths, pid, cam, view in self.train]
        self.num_train_pids = len(train_ids)
        self.num_train_cams = max(cam for _, _, cam, _ in self.train) + 1
        self.num_train_vids = max(2, len(self.train))
        self.queryinfo = self._info(self.query)
        self.galleryinfo = self._info(self.gallery)
        self.num_query_pids = len(self.queryinfo.pid)
        self.num_gallery_pids = len(self.galleryinfo.pid)
        for split, tracklets in (("train", self.train), ("query", self.query), ("gallery", self.gallery)):
            print(f"{split}: {len(tracklets)} tracklets, {len({item[1] for item in tracklets})} identities")

    @staticmethod
    def _info(tracklets):
        return SimpleNamespace(
            pid=sorted({pid for _, pid, _, _ in tracklets}),
            camid=sorted({cam for _, _, cam, _ in tracklets}),
            tranum=sum(len(paths) for paths, _, _, _ in tracklets),
        )

    @staticmethod
    def _read_tracklets(directory, min_seq_len):
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing split directory: {directory}")
        records = []
        for identity in sorted(p for p in directory.iterdir() if p.is_dir()):
            pid = int(identity.name)
            for tracklet in sorted(p for p in identity.iterdir() if p.is_dir()):
                paths = tuple(str(p) for p in sorted(tracklet.glob("*.jpg")))
                if not paths or len(paths) < min_seq_len:
                    continue
                camera = re.search(r"C(\d+)", Path(paths[0]).name)
                if camera is None:
                    raise ValueError(f"Missing camera identifier C<number> in {paths[0]}")
                records.append((paths, pid, int(camera.group(1)), 1))
        if not records:
            raise ValueError(f"No usable tracklets in {directory}. Expected <numeric ID>/<tracklet>/*.jpg")
        return records
