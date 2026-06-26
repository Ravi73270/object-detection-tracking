import argparse
import config

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--classes", type=int, nargs="+", default=None)
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    config.VIDEO_SOURCE = args.cam
    config.MODEL_PATH = args.model
    config.CONF_THRESHOLD = args.conf
    config.FILTER_CLASSES = args.classes
    from main import main
    main()