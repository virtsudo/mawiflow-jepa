from jepa.manager import cfg_point, dat_point, prt_point, dst_point
from utils import log


def main():
    log("INFO", " --- START OF SESSION --- ", start="\n")

    cfg, device = cfg_point()
    data = dat_point(cfg)

    checkpoint = prt_point(cfg, data, device) if cfg.stage in ("all", "pre-train") else None
    if cfg.stage in ("all", "down-stream"):
        dst_point(cfg, data, device, checkpoint)

    log("INFO", " --- END OF SESSION --- ", end="\n")


if __name__ == "__main__":
    main()
