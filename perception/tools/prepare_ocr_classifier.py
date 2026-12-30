"""Give a legacy Paddle OCR orientation classifier its runtime input shape."""

import argparse

import onnx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    args = parser.parse_args()

    model = onnx.load(args.source)
    inputs = model.graph.input
    if len(inputs) != 1 or len(inputs[0].type.tensor_type.shape.dim) != 4:
        raise ValueError("Expected one NCHW classifier input")

    # The legacy graph reuses "?" for unrelated axes. Replace those
    # annotations before TensorRT's ONNX parser creates shape constraints.
    for values in (model.graph.input, model.graph.output, model.graph.value_info):
        for value in values:
            for dim in value.type.tensor_type.shape.dim:
                if dim.dim_param == "?" or dim.dim_value < 0:
                    dim.Clear()
    for dim, size in zip(inputs[0].type.tensor_type.shape.dim, (1, 3, 48, 192)):
        if dim.HasField("dim_value") and dim.dim_value != size:
            raise ValueError(f"Classifier input dimension {dim.dim_value} conflicts with {size}")
        dim.dim_value = size

    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    onnx.save(model, args.output)


if __name__ == "__main__":
    main()
