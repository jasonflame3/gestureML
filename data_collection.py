import asyncio
import os
from bleak import BleakClient, BleakScanner
import pandas as pd

# BLE UUIDs
SERVICE_UUID = "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
CHAR_UUID = "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"

DEVICE_NAME = "GestureESP32"

# Ask for gesture label
gesture_label = input("Enter gesture label: ")
count = 0
collecting = False
data_list = []

# Create folder for gesture if it doesn't exist
folder_path = os.path.join("data", gesture_label)
os.makedirs(folder_path, exist_ok=True)

# ---- FIND NEXT AVAILABLE FILE NUMBER ----
existing_files = [f for f in os.listdir(folder_path) if f.endswith(".csv")]

numbers = []
for f in existing_files:
    try:
        name = os.path.splitext(f)[0]
        num = int(name.split("_")[-1])
        numbers.append(num)
    except:
        pass

next_number = max(numbers) + 1 if numbers else 1

filename = f"sample_{next_number:03d}.csv"
file_path = os.path.join(folder_path, filename)

print(f"Saving files to: {folder_path}")

def notification_handler(sender, data):
    global collecting, data_list,count
    text = data.decode('utf-8').strip()

    if text == "START":
        print(f"Recording session {count}...")
        data_list = []
        collecting = True

    elif text == "END":
        print(f"Done session {count}. Saving to CSV...")
        collecting = False
        filename = f"{gesture_label}_{next_number+count}.csv"
        df = pd.DataFrame(data_list, columns=["ax","ay","az","gx","gy","gz"])
        file_path = os.path.join(folder_path, filename)
        df.to_csv(file_path, index=False)
        print(f"Saved {len(data_list)} samples to {filename}")
        print(df.head(1))
        # global count
        count += 1

    elif collecting:
        try:
            values = list(map(int, text.split(',')))
            data_list.append(values)
        except ValueError:
            print("Malformed line:", text)

async def main():
    # Scan for devices
    devices = await BleakScanner.discover(timeout=10.0)
    target = next((d for d in devices if d.name and DEVICE_NAME in d.name), None)
    if not target:
        print(f"Device {DEVICE_NAME} not found!")
        return

    async with BleakClient(target.address) as client:
        print(f"Connected to {DEVICE_NAME}")
        await client.start_notify(CHAR_UUID, notification_handler)

        print("Waiting for button press on ESP32... Press Ctrl+C to quit.")
        try:
            while True:
                await asyncio.sleep(1)
        except KeyboardInterrupt:
            print("Exiting...")
        await client.stop_notify(CHAR_UUID)

if __name__ == "__main__":
    asyncio.run(main())