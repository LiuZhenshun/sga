# Official SGA in PyTorch


Here is the official PyTorch implementation of SGA proposed in ''*Slot-Guided Alignment with Pre-trained Uni-modal Models for Enhancing Multi-modal Learning*'', which is a flexible framework for multi-modal reprsentation learning, based on code [OGM](https://github.com/GeWu-Lab/OGM-GE_CVPR2022).



## Method Introduction
Pipeline of our SGA framework:
<div  align="center">    
<img src="demo/Framework.png" width = "80%" />
</div>


## Main Dependencies
+ CUDA Version: 11.8
+ PyTorch 2.2.0
+ torchvision 0.17.1
+ python 3.11.6


## CREMA-D 
### Data Preparation
Download Original Dataset：[CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D)

### Pre-processing
As the original CREMA-D dataset has provided the original audio and video files, we simply extract the video frames by running the code. Please change the path inside the file ```data/CREMAD/video_preprocssing.py``` and run command below:
```python data/CREMAD/video_preprecessing.py```
It will generate new folder inside the dataset path:
```~/crema-d-mirror/Image-01-FPS```

### Download pre-trained [CNN14](https://github.com/qiuqiangkong/audioset_tagging_cnn) model
From [link](https://zenodo.org/records/3987831), and put it in  ```models/cnn14/Cnn14_16k_mAP=0.438.pth```


### Train your model: 
You can train your model simply by running:
```python main.py --audio_path path_to_dataset/crema-d-mirror/AudioWAV --visual_path path_to_dataset/crema-d-mirror/```.





