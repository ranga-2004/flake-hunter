"""
test_olympus.py
Tries every known method to open the Olympus LC35 directly.
Run:  py test_olympus.py
"""
import subprocess, sys, time

VID = "1409"
PID = "8000"

print("=" * 60)
print("Olympus LC35 — direct access test")
print("=" * 60)

# ── Method 1: WMI device info ─────────────────────────────────────────────────
print("\n[1] WMI device info for VID_1409...")
ps = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "Get-WmiObject Win32_PnPEntity | "
     "Where-Object { $_.PNPDeviceID -like '*VID_1409*' } | "
     "Select-Object Caption, PNPDeviceID | Format-Table -AutoSize"],
    capture_output=True, text=True, timeout=20)
print(ps.stdout.strip() or "(nothing)")

# ── Method 2: OpenCV MSMF indices 0-9 ────────────────────────────────────────
print("\n[2] OpenCV CAP_MSMF scan (indices 0-9)...")
try:
    import cv2
    found = False
    for i in range(10):
        cap = cv2.VideoCapture(i, cv2.CAP_MSMF)
        if cap.isOpened():
            ret, frame = cap.read()
            print(f"    Index {i}: OPEN  ret={ret}  "
                  f"shape={frame.shape if ret else 'no frame'}")
            cap.release()
            found = True
    if not found:
        print("    No device opened with CAP_MSMF")
except Exception as e:
    print(f"    Error: {e}")

# ── Method 3: dxcam ───────────────────────────────────────────────────────────
print("\n[3] dxcam GPU screen capture test...")
try:
    import dxcam
    cam = dxcam.create()
    frame = cam.grab()
    if frame is not None:
        print(f"    dxcam WORKS  shape={frame.shape}  dtype={frame.dtype}")
    else:
        print("    dxcam created but grab() returned None")
    del cam
except ImportError:
    print("    dxcam not installed — run:  py -m pip install dxcam")
except Exception as e:
    print(f"    dxcam error: {e}")

# ── Method 4: pygrabber DirectShow device list ────────────────────────────────
print("\n[4] DirectShow device list via pygrabber...")
try:
    from pygrabber.dshow_graph import FilterGraph
    devices = FilterGraph().get_input_devices()
    print(f"    {len(devices)} device(s):")
    for i, d in enumerate(devices):
        print(f"      [{i}] {d}")
except ImportError:
    print("    pygrabber not installed — run:  py -m pip install pygrabber")
except Exception as e:
    print(f"    Error: {e}")

# ── Method 5: OpenCV with device name via MSMF ────────────────────────────────
print("\n[5] OpenCV CAP_MSMF with UVC path strings...")
try:
    import cv2
    paths = [
        f"@device_pnp_\\\\?\\usb#vid_{VID}&pid_{PID}",
        f"USB\\VID_{VID}&PID_{PID}",
    ]
    for path in paths:
        cap = cv2.VideoCapture(path, cv2.CAP_MSMF)
        if cap.isOpened():
            ret, frame = cap.read()
            print(f"    PATH '{path}': OPEN  ret={ret}")
            cap.release()
        else:
            print(f"    PATH '{path}': failed")
except Exception as e:
    print(f"    Error: {e}")

print("\n" + "=" * 60)
print("Done — share this output.")
print("=" * 60)
