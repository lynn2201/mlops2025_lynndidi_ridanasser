import subprocess


def main():
    subprocess.run(["python", "scripts/batch_inference.py"], check=True)

