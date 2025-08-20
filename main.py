import argparse
import os

def main():
    parser = argparse.ArgumentParser(description="Multimodal Emotion Recognition")
    parser.add_argument('--config', type=str, default='config.yaml', help='Path to config file')
    parser.add_argument('--mode', type=str, choices=['train', 'eval'], default='train', help='Run mode')
    parser.add_argument('--ckpt', type=str, default='saved_models/mm_emotion_gated_best.pth', help='Checkpoint for eval')
    parser.add_argument('--split', type=str, default='test', help='Dataset split for eval')
    args = parser.parse_args()

    if args.mode == 'train':
        from train import train
        train(config_path=args.config)

    elif args.mode == 'eval':
        from eval import evaluate
        evaluate(config_path=args.config, ckpt_path=args.ckpt, split=args.split)

if __name__ == '__main__':
    main()