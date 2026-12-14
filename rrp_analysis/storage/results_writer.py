import csv
import os

class CsvResultWriter:
    def __init__(self, filename):
        self.filename = filename
        self.initialized = False

    def write(self, result):
        row = {
            "step": result.step,
            **result.values
        }
        
        # Overwrite ("w") on the first write of the run, append ("a") afterward
        mode = "w" if not self.initialized else "a"
        
        os.makedirs(os.path.dirname(self.filename), exist_ok=True)
        with open(self.filename, mode, newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not self.initialized:
                writer.writeheader()
            writer.writerow(row)
            self.initialized = True
