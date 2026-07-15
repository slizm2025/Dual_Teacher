from detectron2.data import DatasetCatalog, MetadataCatalog

from dinoteacher.data.city2bdd_schema import (
    CITY2BDD_CLASS_NAMES,
    remap_city2bdd_annotations,
    validate_city2bdd_class_ids,
)
from dinoteacher.data.datasets.dataset_loaders import load_BDD_instances


SOURCE_BASE = "cityscapes_fine_instance_seg_train"
SOURCE_NAME = "cityscapes_fine_instance_seg_train_city2bdd"
BDD_BASE_TO_CITY2BDD = {
    "BDD_day_train": "BDD_day_train_city2bdd",
    "BDD_day_val": "BDD_day_val_city2bdd",
}


def _remap_registered_dataset(name):
    records = remap_city2bdd_annotations(DatasetCatalog.get(name))
    validate_city2bdd_class_ids(records)
    return records


def _remap_bdd_file(path):
    records = remap_city2bdd_annotations(load_BDD_instances(path))
    validate_city2bdd_class_ids(records)
    return records


def register_city2bdd_datasets():
    if SOURCE_NAME not in DatasetCatalog.list():
        DatasetCatalog.register(
            SOURCE_NAME, lambda: _remap_registered_dataset(SOURCE_BASE)
        )
        base = MetadataCatalog.get(SOURCE_BASE)
        MetadataCatalog.get(SOURCE_NAME).set(
            image_dir=getattr(base, "image_dir", None),
            gt_dir=getattr(base, "gt_dir", None),
            evaluator_type=getattr(base, "evaluator_type", "cityscapes_instance"),
            thing_classes=list(CITY2BDD_CLASS_NAMES),
        )

    for base_name, mapped_name in BDD_BASE_TO_CITY2BDD.items():
        if mapped_name in DatasetCatalog.list():
            continue
        base = MetadataCatalog.get(base_name)
        gt_file = base.gt_dir
        DatasetCatalog.register(
            mapped_name, lambda path=gt_file: _remap_bdd_file(path)
        )
        MetadataCatalog.get(mapped_name).set(
            image_dir=base.image_dir,
            gt_dir=gt_file,
            evaluator_type=base.evaluator_type,
            thing_classes=list(CITY2BDD_CLASS_NAMES),
        )


register_city2bdd_datasets()
