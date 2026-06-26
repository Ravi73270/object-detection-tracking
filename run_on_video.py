import argparse
import config

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.40)
    parser.add_argument("--classes", type=int, nargs="+", default=None)
    parser.add_argument("--no-save", action="store_true")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    config.VIDEO_SOURCE = args.video
    config.MODEL_PATH = args.model
    config.CONF_THRESHOLD = args.conf
    config.FILTER_CLASSES = args.classes
    config.SAVE_VIDEO = not args.no_save
    from main import main
    main()