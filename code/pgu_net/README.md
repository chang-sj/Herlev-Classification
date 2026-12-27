# PGU-net-Model PyTorch1.0 Python3.7 with multi GPUs

This is my contribution to the "PGU-net+: Progressive Growing of U-net+ for Automated Cervical Nuclei Segmentation" in MICCAI2019 workshop MMMI.

Paper link: http://arxiv.org/abs/1911.01062
 Please cite this paper if you find this project helpful for your research.

# Dependencies

python 3.7, CUDA 10.1, numpy 1.17, matplotlib 3.1.1, scikit-image (0.21), scipy (0.3.1), pyparsing (2.4.2), pytorch (1.0) (anaconda is recommended)
other packages could be the latest version.

# Training:

1.Install all dependencies

2.Prepare Herlev data (CamVid-style Pdata). **For downstream classification
   comparison with New_Cervical_Cell_Classify_v4, align splits:**

```bash
# Prefer exact ID match via classify export:
python tools/prepare_herlev_data.py \
  --raw-dir /path/to/Herlev/images \
  --classify-split-manifest data/classify_split_manifest.json

# Or approximate classify protocol (3-class holdout; listing order may differ):
python tools/prepare_herlev_data.py \
  --raw-dir /path/to/Herlev/images \
  --align-classify-split --seed 42
```

This writes `data/Pdata/pdata_index.json` (0000.png ↔ original Herlev stem).
Legacy default remains 7-folder 70/10/20 and does **not** match classify v4.

3.For PGU-net+: Progressive Growing of U-net+,
python train_PG.py

For the U-net structure in the ﬁnal stag,
python train.py

# Testing:
For testing,
python test.py

# Export class-id masks for classification multi-channel input:
python predict.py --weights weights/train_PG_256/best_model.pth --split all --for-cls
# Then in classify project: python -m cervical_cell_classify.precompute_pgu_segmentation ...

# Distributed training mode
In the later stage, several parallel and distributed training methods of multi GPU are added，参考自https://github.com/tczhangzhi/pytorch-distributed

1.nn.DataParallel 简单方便的 nn.DataParallel

2.torch.distributed 使用 torch.distributed 加速并行训练

3.torch.multiprocessing 使用 torch.multiprocessing 取代启动器

4.apex 使用 apex 再加速

5.horovod horovod 的优雅实现

For the U-net structure with 5 distributed training methods above

python train_256_DataParallel.py for nn.DataParallel

python train_256_distributed.py for torch.distributed

python train_256_multiprocessing.py for torch.multiprocessing

python train_256_apex.py for apex

python train_256_horovod.py for horovod

实验结果如下图（apex和horovod存在一些bug）：

<img src="./D-D-M.png" width=50%>
