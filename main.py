import argparse
import sys
from colorama import Fore, Style, init

init(autoreset=True)

def cmd_train(args):
    print(Fore.CYAN + "=== Phase 1: Loading & Cleaning Dataset ===")
    from src.preprocessing import load_cleaned_data
    df = load_cleaned_data()
    print(Fore.GREEN + f"Dataset ready: {len(df)} emails")

    print(Fore.CYAN + "\n=== Phase 2: Training Model ===")
    from src.train import train_model
    from sklearn.model_selection import train_test_split
    from config import TEST_SIZE, RANDOM_STATE
    pipeline, metrics = train_model()
    print(Fore.GREEN + f"\nTraining complete!")
    print(f"  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  F1 Score : {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall   : {metrics['recall']:.4f}")

def cmd_predict(args):
    print(Fore.CYAN + "=== Email Spam Predictor ===")
    print("Type or paste an email body. Enter a blank line when done. Type 'quit' to exit.\n")
    from src.predict import predict_email
    while True:
        print(Fore.YELLOW + "Email body (blank line to submit):")
        lines = []
        while True:
            try:
                line = input()
            except EOFError:
                break
            if line.lower() == 'quit':
                sys.exit(0)
            if line == "":
                break
            lines.append(line)
        text = "\n".join(lines)
        if not text.strip():
            continue
        result = predict_email(text)
        color = Fore.RED if result["label"] == "spam" else Fore.GREEN
        print(color + f"\nResult: {result['label'].upper()}")
        print(f"  Spam probability : {result['spam_probability']:.2%}")
        print(f"  Confidence       : {result['confidence']:.2%}\n")

def cmd_gmail(args):
    dry_run = not args.apply
    mode = "DRY RUN (no changes will be made)" if dry_run else "LIVE MODE — spam will be moved!"
    print(Fore.CYAN + f"=== Gmail Spam Scan — {mode} ===\n")
    if not dry_run:
        confirm = input(Fore.RED + "Are you sure you want to modify emails? (yes/no): ")
        if confirm.lower() != 'yes':
            print("Aborted.")
            sys.exit(0)
    from src.gmail_integration import scan_inbox
    results = scan_inbox(dry_run=dry_run)
    print(Fore.GREEN + f"\nScan complete.")
    print(f"  Total scanned : {results['total_scanned']}")
    print(f"  Spam detected : {results['spam_detected']}")
    print(f"  Ham detected  : {results['ham_detected']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Email Spam Detector CLI")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("train", help="Download data, clean, and train model")
    subparsers.add_parser("predict", help="Interactively predict spam for pasted email text")

    gmail_parser = subparsers.add_parser("gmail", help="Scan Gmail inbox for spam")
    gmail_parser.add_argument("--apply", action="store_true",
                              help="Actually move spam emails (default: dry run)")

    args = parser.parse_args()

    if args.command == "train":
        cmd_train(args)
    elif args.command == "predict":
        cmd_predict(args)
    elif args.command == "gmail":
        cmd_gmail(args)
    else:
        parser.print_help()