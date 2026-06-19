# MultiModal_Ergonomic_Paper_Public
This is the implimentation of the paper "Multimodal Human-State Risk Modeling Framework for Proactive Occupational Safety"
Master_Server.py -> Handles all three persons interms of all three Camera and 12 IMU and Environment Sensors.
Client_RPI_Script_IMU.py -> used for all 12 IMUs except IMU4. change IMU_ID = "IMU1", IMU_ID = "IMU2", ....., IMU_ID = "IMU12"
Client_RPI_Script_IMU_ENV.py -> Only for IMU4 and Environment Sensors.
