import subprocess

print("=" * 50)
print("Checking for Olympus / LC35 device...")
print("=" * 50)

cmds = [
    ("Camera class devices",
     "Get-PnpDevice -Class Camera | Select-Object FriendlyName, Status | Format-Table -AutoSize"),

    ("Image class devices",
     "Get-PnpDevice -Class Image | Select-Object FriendlyName, Status | Format-Table -AutoSize"),

    ("All Olympus / LC devices",
     "Get-PnpDevice | Where-Object { $_.FriendlyName -like '*LC*' -or $_.FriendlyName -like '*Olympus*' -or $_.FriendlyName -like '*microscope*' } | Select-Object FriendlyName, InstanceId, Status | Format-Table -AutoSize"),

    ("Media Foundation devices (video)",
     "[Windows.Media.Devices.MediaDevice,Windows.Media,ContentType=WindowsRuntime] | Out-Null; Add-Type -AssemblyName System.Runtime.WindowsRuntime; 'done'"),
]

for label, cmd in cmds:
    print(f"\n--- {label} ---")
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command", cmd],
        capture_output=True, text=True, timeout=15
    )
    out = r.stdout.strip()
    err = r.stderr.strip()
    if out:
        print(out)
    if err and "error" in err.lower():
        print("ERR:", err[:200])
    if not out and not err:
        print("(nothing found)")

# Also try dxcam availability
print("\n--- Checking dxcam (fast screen capture) ---")
try:
    import dxcam
    print("dxcam is INSTALLED")
except ImportError:
    print("dxcam not installed  (run:  py -m pip install dxcam)")

# Try mss
print("\n--- Checking mss ---")
try:
    import mss
    with mss.mss() as s:
        monitors = s.monitors
    print(f"mss is INSTALLED  |  {len(monitors)-1} monitor(s) detected")
    for i, m in enumerate(monitors[1:], 1):
        print(f"  Monitor {i}: {m['width']}x{m['height']} at ({m['left']},{m['top']})")
except ImportError:
    print("mss not installed  (run:  py -m pip install mss)")

print("\n" + "=" * 50)
print("Done. Share this output.")
print("=" * 50)
