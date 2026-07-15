import copy


CITY2BDD_CLASS_NAMES = (
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
)
CITY2BDD_SCHEMA_VERSION = 1
CITY2BDD_SPARSE_TO_CONTIGUOUS = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 6: 5, 7: 6}


def remap_city2bdd_annotations(dataset_dicts):
    remapped_dicts = copy.deepcopy(dataset_dicts)
    for dict_per_image in remapped_dicts:
        annotations = []
        for annotation in dict_per_image.get("annotations", []):
            sparse_id = annotation["category_id"]
            if sparse_id not in CITY2BDD_SPARSE_TO_CONTIGUOUS:
                continue
            annotation["category_id"] = CITY2BDD_SPARSE_TO_CONTIGUOUS[sparse_id]
            annotations.append(annotation)
        dict_per_image["annotations"] = annotations
    return remapped_dicts


def validate_city2bdd_class_ids(dataset_dicts):
    class_ids = {
        annotation["category_id"]
        for dict_per_image in dataset_dicts
        for annotation in dict_per_image.get("annotations", [])
    }
    invalid = class_ids - set(range(len(CITY2BDD_CLASS_NAMES)))
    if invalid:
        raise ValueError("City->BDD annotations contain invalid class ids: {}".format(sorted(invalid)))
    return class_ids
