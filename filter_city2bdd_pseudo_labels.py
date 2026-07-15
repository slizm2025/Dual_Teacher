#!/usr/bin/env python3

import argparse
import os
import pickle
import tempfile


def parse_args():
    parser = argparse.ArgumentParser(description="Filter City->BDD expert pseudo labels")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument(
        "--num-classes",
        type=int,
        required=True,
        help="detector class count; a pseudo-label class id >= this or a "
        "class_probs width > this is a structural error",
    )
    return parser.parse_args()


def filter_records(records, threshold, num_classes):
    for record in records:
        instances = record["instances_dino"]
        instances = instances[instances.scores >= threshold]
        if len(instances) and int(instances.pred_classes.max()) >= num_classes:
            raise ValueError(
                "pseudo labels contain a class id >= {}".format(num_classes)
            )
        if instances.has("class_probs") and instances.class_probs.shape[1] > num_classes:
            raise ValueError(
                "pseudo-label class probability width {} exceeds num_classes {}".format(
                    instances.class_probs.shape[1], num_classes
                )
            )
        record["instances_dino"] = instances
    return records


def main(args):
    with open(args.input, "rb") as stream:
        records = pickle.load(stream)
    records = filter_records(records, args.threshold, args.num_classes)
    output_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(output_dir, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix="city2bdd_labels_", suffix=".pkl", dir=output_dir)
    try:
        with os.fdopen(fd, "wb") as stream:
            pickle.dump(records, stream)
        os.replace(temp_path, args.output)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


if __name__ == "__main__":
    main(parse_args())
