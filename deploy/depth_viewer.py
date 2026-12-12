"""Desktop viewer for the latest normalized PIE depth frame."""

import os
import subprocess
import sys
import time
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk

from pie_go2.depth_stream import HEADER, SIZE


REMOTE = ('cd "$HOME/ych/piecam30_11000" && exec env PYTHONPATH=ort118:vendor:. '
          'OPENBLAS_NUM_THREADS=1 "$HOME/miniforge3/envs/rlgym310/bin/python" '
          '-B -m pie_go2.depth_stream')


class Viewer:
  def __init__(self, root):
    self.root = root
    root.title("PIECAM30_11000  |  Depth  60 x 86")
    root.configure(bg="#141619", padx=18, pady=12)
    root.resizable(False, False)
    root.option_add("*Font", "{Noto Sans CJK SC} 11")
    root.option_add("*Label.background", "#141619")
    root.option_add("*Label.foreground", "#e8e9ec")
    bar = tk.Frame(root, bg="#141619")
    bar.pack(fill="x")
    tk.Label(bar, text="PIE   /   D435i     60 × 86", font=("DejaVu Sans", 13, "bold")).pack(side="left")
    for title, preview in [("跟随控制节点", False), ("只读相机预览", True)]:
      tk.Button(bar, text=title, command=lambda p=preview: self.connect(p),
                bg="#34383f", fg="white", relief="flat").pack(side="right", padx=3)
    self.status = tk.Label(root, anchor="w", fg="#76e7c7")
    self.status.pack(fill="x", pady=7)
    self.canvas = tk.Canvas(root, width=688, height=480, bg="#141619", highlightthickness=0)
    self.canvas.pack()
    self.panel = self.canvas.create_image(0, 0, anchor="nw")
    self.readout = tk.Label(root, anchor="w")
    self.readout.pack(fill="x")
    self.proc = None
    self.image = None
    self.connect("--preview" in sys.argv)
    root.protocol("WM_DELETE_WINDOW", self.close)
    self.tick()

  def stop(self):
    if self.proc:
      try:
        self.proc.stdin.close()
      except BrokenPipeError:
        pass  # SSH may have exited with an acknowledgement still buffered.
      self.proc.terminate()
      self.proc.wait()
      self.proc.stdout.close()

  def close(self):
    self.stop()
    self.root.destroy()

  def connect(self, preview, *, retry=False):
    self.stop()
    self.preview = preview
    self.retry_at = None
    self.status.config(text="只读预览 · 相机预热中" if preview else "等待控制节点的深度输入", fg="#efbc72")
    self.proc = subprocess.Popen(
      ["ssh", "-T", "-C", "-oBatchMode=yes", "-oConnectTimeout=12", "-oServerAliveInterval=4",
       "-oServerAliveCountMax=2", "unitree@192.168.2.162", REMOTE + (" --preview" if preview else "")],
      stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    os.set_blocking(self.proc.stdout.fileno(), False)
    self.buffer = bytearray()
    self.last = None
    if not retry:
      self.image = None
    elif self.image is not None:
      self.status.config(text="重连中 · 画面已冻结，非实时", fg="#ff946c")
    self.readout.config(text="")

  def render(self, data):
    number, mode, vx, wz, age = HEADER.unpack_from(data)
    mode = mode.rstrip(b"\0").decode()
    frame = np.frombuffer(data, np.uint8, offset=HEADER.size).reshape(2, 60, 86)[-1]
    self.image = ImageTk.PhotoImage(Image.fromarray(frame).resize((688, 480), Image.Resampling.NEAREST))
    self.canvas.itemconfig(self.panel, image=self.image)
    source = {"preview": "只读相机预览 · 未接管", "wait_rc": "待机 · 等待手柄连接或回中",
              "wait_pose": "待机 · 等待趴稳",
              "wait_depth": "待机 · 等待深度", "wait": "待机 · 等待 START"}.get(mode, f"控制节点 · {mode}")
    cmd = "" if mode == "preview" else f"      vx {vx:.2f} m/s      wz {wz:.2f} rad/s"
    self.status.config(text=f"{source}      #{number}      机载帧龄 {age*1000:.0f} ms{cmd}", fg="#76e7c7")
    mid = np.median(frame[28:32, 41:45])*3/255
    self.readout.config(text=f"当前中心 4 × 4 中位数   {mid:.2f} m       |       3 m 包含无效填充值与远距离截断")
    self.last = time.monotonic()

  def tick(self):
    chunk = self.proc.stdout.read()
    if chunk:
      self.buffer.extend(chunk)
      end = len(self.buffer) // SIZE * SIZE
      if end:
        try:
          self.proc.stdin.write(b"+")
          self.proc.stdin.flush()
        except BrokenPipeError:
          pass
        self.render(self.buffer[end-SIZE:end])
        del self.buffer[:end]
    code = self.proc.poll()
    if code is not None or (self.last and time.monotonic() - self.last > .5):
      msg = "连接结束或相机占用" if code is not None else "深度流中断"
      if code in (75, 255):
        msg = "SSH 断开 · 正在重新连接显示"
        self.retry_at = self.retry_at or time.monotonic() + 2
      if self.image is not None:
        msg += " · 画面已冻结，非实时"
      self.status.config(text=msg, fg="#ff946c")
      self.readout.config(text="")
    if self.retry_at and time.monotonic() >= self.retry_at:
      self.connect(self.preview, retry=True)
    self.root.after(40, self.tick)


if __name__ == "__main__":
  root = tk.Tk()
  viewer = Viewer(root)
  root.mainloop()
