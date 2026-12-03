# SNUNET

双时相遥感影像变化检测的 PyTorch 实验代码。`model/SNUModels.py` 包含 SNUNet-CD 模型及其 ECAM 变体，仓库也包含 DSIFN 等模型实现。

## 环境与数据

```bash
python -m pip install torch torchvision numpy opencv-python matplotlib scikit-learn torchsummary
```

在 `args.py` 中设置数据集名称。按脚本约定，在 `data/<dataset>/train/<bili>/` 和 `data/<dataset>/pred/` 下分别准备 `image1/`、`image2/` 和 `label/`。训练加载器读取同名 `.jpg` 文件。默认评估脚本读取 `.bmp` 输入和 `.png` 标签，使用其他格式时请调整脚本中的匹配规则。仓库不包含数据或模型权重。

## 训练与评估

```bash
python train_shiyan_gpu.py
python test.py
```

两个入口默认使用 DSIFN。运行 SNUNet-CD 时，请将两个入口中的模型初始化切换为 `SNUNet_ECAM()`，并把 `test.py` 中的权重路径指向对应的 SNUNet 权重。运行评估前请创建 `data/result/`。
