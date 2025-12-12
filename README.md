## Continual Hyperbolic Learning of Instances and Classes
PyTorch implementation of _Continual Hyperbolic Learning of Instances and Classes_ paper.


![HyperCLIC Visualization](https://anonymous.4open.science/r/HyperCLIC/method.jpg?raw=true)

## Getting started
Our code is based on the [Avalanche](https://github.com/ContinualAI/avalanche.git@d752103e838babda2e22e2771d5630561c9496c0) continual code base that was used for the 3rd CLVision Challenge on instance-level classification in EgoObjects. The recommended setup steps are as follows:
```bash
git clone https://anonymous.4open.science/r/HyperCLIC.git
cd clvision-challenge-2022
pyenv install 3.9.0
pyenv virtualenv 3.9.0 clvision_env
pyenv activate clvision_env
```
1. **Install [pyenv]([https://docs.conda.io/projects/conda/en/latest/user-guide/install/download.html](https://github.com/pyenv/pyenv-installer))**

2. **Clone the repo** and **create the pyenv environment**:
```bash
git clone https://anonymous.4open.science/r/HyperCLIC.git
cd clvision-challenge-2022
pyenv install 3.9.0
pyenv virtualenv 3.9.0 clvision_env
pyenv activate clvision_env
```
3. **Download the correct libraries**:
```
pip install -r requirements.txt
pip install avalanche-lib
wget https://download.pytorch.org/whl/cu116/torch-1.12.0%2Bcu116-cp39-cp39-linux_x86_64.whl
wget https://download.pytorch.org/whl/cu116/torchvision-0.13.0%2Bcu116-cp39-cp39-linux_x86_64.whl
wget https://download.pytorch.org/whl/cu116/torchaudio-0.12.0%2Bcu116-cp39-cp39-linux_x86_64.whl
pip install torch-1.12.0+cu116-cp39-cp39-linux_x86_64.whl
pip install torchvision-0.13.0+cu116-cp39-cp39-linux_x86_64.whl
pip install torchaudio-0.12.0+cu116-cp39-cp39-linux_x86_64.whl
pip install torchmetrics==0.10.3
pip install networkx==2.8.8
pip install -r requirements.txt
```  

4. **Setup your IDE** so that the avalanche submodule is included in the *PYTHONPATH*. Note: you have to include the top-level folder, not `avalanche/avalanche`!
   1. For Jetbrains IDEs (PyCharm), this can be done from the *Project* pane (usually on the right) by right-clicking on the "avalanche" folder -> "Mark Directory as" -> "Sources Root".
   2. For VS Code, follow the [official documentation](https://code.visualstudio.com/docs/python/environments#_use-of-the-pythonpath-variable).

4. **Download and extract the dataset**: in order to download the dataset, follow the instructions on their [EgoObjects website](https://github.com/facebookresearch/EgoObjects).
The final directory structure should be like this:

```
$HOME/dataset/
├── ego_objects_challenge_test.json
├── ego_objects_challenge_train.json
├── images
│   ├── 07A28C4666133270E9D65BAB3BCBB094_0.png
│   ├── 07A28C4666133270E9D65BAB3BCBB094_100.png
│   ├── 07A28C4666133270E9D65BAB3BCBB094_101.png
│   ├── ...
```

5. **Running experiments** You can find the job files to run the experiments in the paper under /job_files/egoobject/.
6. **Main code blocks** 
   1. starting_template_instance_classification.py is the main file to start the run from
   2. The HyperCLIC implmentation is in hyperbolic_icarl.py 
   3. The hierarchical metric implementations are in hierarchical_metrics.py
   4. Analysis of the results are in data_analysis_networkx.py, data_analysis.py, and real_qualitative_analysis.py
   5. The hierarchies are under ./json_files/
   6. The dataset json files are under ./dataset/

## EgoObjects hierarchy
You can find the EgoObject hierarchy in ./json_files/parent_child_ego_roothighest.json

## Dataset: 3rd CLVision Workshop @ CVPR 2022 Challenge

We use the official starting repository for the **Continual Learning Challenge** held in the **3rd CLVision Workshop @ CVPR 2022**.
Please refer to the [**challenge website**](https://sites.google.com/view/clvision2022/challenge) for more details!

The starting template for the object classification track is based on the strategies from Avalanche.
We suggest you study the [From Zero To Hero tutorials](https://avalanche.continualai.org/from-zero-to-hero-tutorial/01_introduction) to learn about Avalanche.
The Avalanche repo will be updated by the community to fix bugs and integrate suggestions so make sure that you are using the correct version for the HyperCLIC code.

