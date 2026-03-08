# Taran Nagra's Dissertation Project

This is my project for 6001CEM. This project is a Text to American Sign Language translator using image classification.

## Dataset Used

The dataset has been sourced from [here](https://gts.ai/dataset-download/american-sign-language-dataset/), which is made available by Globose Technology Solutions. This dataset is made up of 2,250 images, and 36 classes.

## Preparing Environment

As the code is a Python file, it's held in a singular Python file, [main.py](./main.py). I personally used a Windows 11 machine running the Windows Subsystem for Linux (WSL2) which streamlined the install for the packages since native Windows support for PyTorch seemed unavailable. Therefore, I used [uv](https://astral.sh/uv), which is significantly more faster than the traditional `venv`.

### Installing Requirements

This can either be ran using - uv is in brackets to signify that it is optional:

```bash
(uv) pip install -r requirements.txt
(uv) pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

Or by running the [installer script](./install.sh).

```bash
chmod +x install.sh
./install.sh
```

This will streamline the install for 'uv', activate the environment and install the required packages.

### Pulling Dataset

The dataset can be automatically pulled and initialised in the working directory by using the [pull script](./pull.sh). This assumes that the following tools are installed:

- cURL
- 7z

This script is simple and only pulls and extracts the dataset to the root directory, removing the duplicated dataset nested inside.

## Running Program

Once you have determined that everything has been correctly installed, you can simply run:

```bash
python3 main.py
```

And the script will begin running.

### Video Demonstration

A video demonstration has been recorded for a code review and a small explanation of what the code is doing. To seek, [click here](https://livecoventryac-my.sharepoint.com/:v:/g/personal/nagrat_uni_coventry_ac_uk/ESvzgma736ZKmOWWbGOpnQIBo81MBBg85xlzgtq-z6XYIA?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=DqMK8E), or copy and paste the following link in your browser:

```
https://livecoventryac-my.sharepoint.com/:v:/g/personal/nagrat_uni_coventry_ac_uk/ESvzgma736ZKmOWWbGOpnQIBo81MBBg85xlzgtq-z6XYIA?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=DqMK8E
```

> [!IMPORTANT]
> The microphone that I had used to record the video is generally quiet and is so on the video, so please turn the volume up.
