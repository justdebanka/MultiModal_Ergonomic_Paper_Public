import time
import math
import socket
import json
import numpy as np
import RPi.GPIO as GPIO
import board
import adafruit_dht
import serial


IMU_ID = "IMU4_ENV"

SERVER_IP = "192.168.4.10"
PORT = 5005
SAMPLING_RATE_HZ = 50
DT = 1.0 / SAMPLING_RATE_HZ

# Hardware GPIO / Bus Registers
MPU6050_ADDR = 0x68
MQ135_PIN = 27
DHT_PIN = board.D17
SERIAL_PORT = '/dev/ttyACM0'
BAUD_RATE = 9600


ENV_SAMPLE_INTERVAL_SEC = 2.0


hardware_pass = True


try:
    import smbus
    bus = smbus.SMBus(1)
    bus.write_byte_data(MPU6050_ADDR, 0x6B, 0x00)
    print(f"[{IMU_ID}] MPU6050 I2C connection: OK.")
except Exception as e:
    print(f"[{IMU_ID}] HARDWARE ERROR: MPU6050 initialization failed: {e}")
    hardware_pass = False


try:
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(MQ135_PIN, GPIO.IN)
    print(f"[{IMU_ID}] MQ135 GPIO configuration: OK.")
except Exception as e:
    print(f"[{IMU_ID}] HARDWARE ERROR: MQ135 setup failed: {e}")
    hardware_pass = False


try:
    dht_sensor = adafruit_dht.DHT11(DHT_PIN)
    print(f"[{IMU_ID}] DHT11 Sensor configuration: OK.")
except Exception as e:
    print(f"[{IMU_ID}] HARDWARE ERROR: DHT11 setup failed: {e}")
    hardware_pass = False


try:
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
    print(f"[{IMU_ID}] Arduino Serial MAX4466 connection: OK.")
except Exception as e:
    print(f"[{IMU_ID}] SERIAL ERROR: Arduino noise module missing or offline: {e}")
    ser = None  # Allow continuation with warning fallback

if not hardware_pass:
    print(f"\n[{IMU_ID}] CRITICAL SENSOR INIT FAILURE. Verify hardware connections and restart.")
    exit()

def read_imu_dynamics():
    data = bus.read_i2c_block_data(MPU6050_ADDR, 0x3B, 14)
    ax = int.from_bytes(data[0:2],   byteorder='big', signed=True) / 16384.0
    ay = int.from_bytes(data[2:4],   byteorder='big', signed=True) / 16384.0
    az = int.from_bytes(data[4:6],   byteorder='big', signed=True) / 16384.0
    gx = int.from_bytes(data[8:10],  byteorder='big', signed=True) / 131.0
    gz = int.from_bytes(data[12:14], byteorder='big', signed=True) / 131.0
    return ax, ay, az, gx, gz


try:
    while True:
        client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        print(f"\n[{IMU_ID}] Searching for master cluster server at {SERVER_IP}:{PORT}...")
        
        while True:
            try:
                client_socket.connect((SERVER_IP, PORT))
                reg_packet = json.dumps({"register_id": IMU_ID, "hardware_status": "OK"}) + "\n"
                client_socket.sendall(reg_packet.encode('utf-8'))
                print(f"[{IMU_ID}] Handshake accepted! Sitting in lockstep until master authorization...")
                break
            except socket.error:
                print(f"[{IMU_ID}] Master server offline. Re-trying endpoint link in 2 seconds...")
                time.sleep(2)
                
        stream_authorized = False
        try:
            server_command = client_socket.recv(1024).decode('utf-8')
            if "START_STREAM" in server_command:
                print(f"[{IMU_ID}] SUCCESS: Cluster broadcast received! Stream processing engaged.")
                stream_authorized = True
            elif "REJECT_CONN" in server_command or "CLUSTER_RESET" in server_command:
                print(f"[{IMU_ID}] Rejected by server orchestration rules.")
                client_socket.close()
                time.sleep(3)
                continue
        except socket.error:
            client_socket.close()
            continue

        pitch, yaw = 0.0, 0.0
        last_env_read_time = 0.0  # Force immediate sensor check upon startup

        if stream_authorized:
            try:
                while True:
                    loop_start = time.perf_counter()
                    current_time = time.time()
                    
                    # 1. Standard 50Hz IMU Extraction
                    ax, ay, az, gx, gz = read_imu_dynamics()
                    denominator = math.sqrt(ay**2 + az**2)
                    acc_pitch = math.degrees(math.atan2(-ax, denominator)) if denominator != 0 else 0.0
                    pitch = 0.96 * (pitch + gx * DT) + 0.04 * acc_pitch
                    yaw += gz * DT
                    
                    # 2. Non-Blocking Environmental Interval Check
                    env_update_ready = False
                    env_payload = {"temp": None, "hum": None, "gas": None, "noise": None}
                    
                    if current_time - last_env_read_time >= ENV_SAMPLE_INTERVAL_SEC:
                        env_update_ready = True
                        last_env_read_time = current_time
                        
                        
                        try:
                            env_payload["temp"] = dht_sensor.temperature
                            env_payload["hum"] = dht_sensor.humidity
                        except RuntimeError:
                            pass # Intermittent DHT read failures can be skipped safely
                            
                        
                        env_payload["gas"] = "GasDetected" if GPIO.input(MQ135_PIN) == 0 else "Normal"
                        
                        
                        if ser and ser.in_waiting:
                            try:
                                raw_noise = ser.readline().decode(errors='ignore').strip()
                                if "Sound Level:" in raw_noise:
                                    clean_noise = raw_noise.split("Sound Level:")[-1].replace("dB", "").strip()
                                    env_payload["noise"] = float(clean_noise)
                            except Exception:
                                pass

                    
                    payload = {
                        "id": IMU_ID,
                        "timestamp": current_time,
                        "pitch": round(pitch, 2),
                        "yaw": round(yaw, 2),
                        "env_update": env_update_ready,
                        "env_data": env_payload
                    }
                    
                    client_socket.sendall((json.dumps(payload) + "\n").encode('utf-8'))
                    
                    elapsed = time.perf_counter() - loop_start
                    if elapsed < DT:
                        time.sleep(DT - elapsed)
                        
            except socket.error as e:
                print(f"\n[{IMU_ID}] INTERLOCK RESET: Connection dropped or system interlock tripped ({e}).")
            finally:
                client_socket.close()
                time.sleep(1)

finally:
    GPIO.cleanup()
    try: dht_sensor.exit()
    except: pass
    if ser: ser.close()
