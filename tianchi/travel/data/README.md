# Local competition inputs

Competition records, vocabulary files, images, generated SFT datasets and predictions are not distributed in this source release. Obtain inputs through the organizers under their access conditions.

Place `train.jsonl` and `test_b.jsonl` in `tianchi/travel/`, the original Task2 vocabulary in `tianchi/travel/data/task2_label_vocab.json`, and images in `tianchi/travel/data/media_cache/` using original URL basenames. Existing download tooling can retrieve URLs present in authorized input files; it does not grant access or redistribution rights.

Build training-only co-occurrence groups after obtaining the data:

```bash
python tianchi/travel/src/build_task2_feature_groups.py \
  --train_file tianchi/travel/train.jsonl \
  --output_file tianchi/travel/data/task2_feature_groups.json
```

Training and prediction builders generate `test_b/data/` and dataset registration files. These files are ignored by Git. For research evaluation, partition original document IDs before constructing SFT variants or label statistics, and derive feature groups only from the training partition.

The historical cached submission additionally requires saved Task1 predictions, Task2 predictions and the final Task2 single-task output described in `../test_b/README.md`. They are not included here.
