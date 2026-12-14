import os
import pickle
import pprint

def dump_step_to_text(pkl_path, txt_path):
    """Load a single RRP step file and dump all contents into a text file."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    with open(txt_path, "w", encoding="utf-8") as out:
        out.write(f"=== Dump of {pkl_path} ===\n\n")
        for key, value in data.items():
            out.write(f"\n--- {key} ---\n")
            out.write(pprint.pformat(value, width=120))
            out.write("\n")

def main():
    directory = "rrp_raw_steps"

    step1 = os.path.join(directory, "rrp_step_01000.pkl")
    # step_last = os.path.join(directory, "rrp_step_18707.pkl")

    dump_step_to_text(step1, "rrp_step_01000_dump.txt")
    # dump_step_to_text(step_last, "rrp_step_18707_dump.txt")

    print("Done. Text files created.")

if __name__ == "__main__":
    main()
