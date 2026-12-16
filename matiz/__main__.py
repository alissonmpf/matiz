"""Desktop window: open an image and see which colors it has.

    uv run python -m matiz [image]
"""

import pickle
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from matiz.palette import describe
from matiz.train import MODEL

BAR_WIDTH = 280


class App:
    def __init__(self, root, model):
        self.model = model
        top = ttk.Frame(root, padding=12)
        top.pack(fill="x")
        ttk.Button(top, text="Open image…", command=self.pick).pack(side="left")
        self.file = ttk.Label(top, text="PNG, JPEG, WebP, GIF or BMP")
        self.file.pack(side="left", padx=12)

        body = ttk.Frame(root, padding=(12, 0, 12, 12))
        body.pack(fill="both", expand=True)
        self.preview = ttk.Label(body)
        self.preview.pack(side="left", anchor="n")
        self.colors = ttk.Frame(body)
        self.colors.pack(side="left", anchor="n", padx=(16, 0))
        self.colors.columnconfigure(1, weight=1)  # spare width goes between the name and the share

    def pick(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.webp *.gif *.bmp")])
        if path:
            self.show(path)

    def show(self, path):
        try:
            image = Image.open(path)
            image.load()
        except OSError as error:
            messagebox.showerror("Matiz", f"Could not open {Path(path).name}:\n{error}")
            return

        preview = image.copy()
        preview.thumbnail((420, 420))
        self.photo = ImageTk.PhotoImage(preview)  # Tk drops an image Python no longer references
        self.preview.configure(image=self.photo)
        self.file.configure(text=Path(path).name)

        for child in self.colors.winfo_children():
            child.destroy()
        bar = tk.Canvas(self.colors, width=BAR_WIDTH, height=24, highlightthickness=0)
        bar.grid(row=0, column=0, columnspan=3, pady=(0, 12))
        x = 0
        for row, (name, runner_up, rgb, share) in enumerate(describe(image, self.model), start=1):
            color = "#{:02x}{:02x}{:02x}".format(*rgb)
            bar.create_rectangle(x, 0, x + share * BAR_WIDTH, 24, fill=color, width=0)
            x += share * BAR_WIDTH
            swatch = tk.Frame(self.colors, bg=color, width=24, height=24,
                              highlightthickness=1, highlightbackground="#c8c8c8")
            swatch.grid(row=row, column=0, pady=3)
            label = f"{name} / {runner_up}" if runner_up else name
            ttk.Label(self.colors, text=label).grid(row=row, column=1, sticky="w", padx=10)
            ttk.Label(self.colors, text=f"{share:.0%}   {color}").grid(row=row, column=2, sticky="e")


def main():
    if not MODEL.exists():
        sys.exit("No model yet. Train it first: uv run python -m matiz.train")
    root = tk.Tk()
    root.title("Matiz")
    app = App(root, pickle.loads(MODEL.read_bytes()))
    if len(sys.argv) > 1:
        app.show(sys.argv[1])
    root.mainloop()


if __name__ == "__main__":
    main()
