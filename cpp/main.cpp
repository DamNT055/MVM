// Gas leak detection with the YOLO ONNX model: C++ example (ONNX Runtime C++ API + OpenCV).
//
//   gasyolo <model.onnx> <image> [result.png]
//
// The model takes one grey image as float32 (1, 1, 512, 512), values 0-255, and returns the final objects:
//   boxes  float32 (K, 4)         x1 y1 x2 y2 in pixels of the 512 x 512 input
//   scores float32 (K)            confidence of each object, highest first
//   masks  uint8 (K, 512, 512)    1 = gas, one mask per object
//   mask   uint8 (512, 512)       all objects together
// Confidence > 0.5, NMS, merging of overlapping boxes and the 50-pixel rule are inside the model.
// The program prints the objects and saves the image with the gas in red and a yellow box + "gas <confidence>".
// It runs on the GPU (CUDA) when the ONNX Runtime GPU release is used, else on the CPU.
#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.onnx> <image> [result.png]\n", argv[0]);
        return 1;
    }
    const std::string model_path = argv[1], image_path = argv[2], out_path = argc > 3 ? argv[3] : "result.png";
    constexpr int SIZE = 512;
    try {
        // 1. Load the model on the GPU (CUDA); the CPU-only ONNX Runtime release has no CUDA, then run on the CPU
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "gas");
        Ort::SessionOptions options;
        const char* device = "CUDA";
        try {
            OrtCUDAProviderOptions cuda{};  // GPU 0; ops CUDA cannot run fall back to the CPU
            options.AppendExecutionProvider_CUDA(cuda);
        } catch (const Ort::Exception& e) {
            device = "CPU";
            std::fprintf(stderr, "CUDA not available (%s), running on the CPU\n", e.what());
        }
#ifdef _WIN32
        const std::wstring model_w(model_path.begin(), model_path.end());  // ONNX Runtime wants a wide path on Windows
        Ort::Session session(env, model_w.c_str(), options);
#else
        Ort::Session session(env, model_path.c_str(), options);
#endif

        // 2. Read the image as grey and bring it to 512 x 512, values 0-255 as float
        const cv::Mat grey = cv::imread(image_path, cv::IMREAD_GRAYSCALE);
        if (grey.empty()) {
            std::fprintf(stderr, "cannot read %s\n", image_path.c_str());
            return 1;
        }
        cv::Mat input;
        cv::resize(grey, input, cv::Size(SIZE, SIZE));  // no change for a 512 x 512 image
        input.convertTo(input, CV_32F);

        // 3. Run the model
        const std::array<int64_t, 4> shape{1, 1, SIZE, SIZE};
        const Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value tensor = Ort::Value::CreateTensor<float>(memory, input.ptr<float>(), SIZE * SIZE, shape.data(),
                                                            shape.size());
        const char* input_names[] = {"grey"};
        const char* output_names[] = {"boxes", "scores", "masks", "mask"};
        session.Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1, output_names, 4);  // warm-up: the first run sets up the GPU
        const auto start = std::chrono::steady_clock::now();
        std::vector<Ort::Value> out = session.Run(Ort::RunOptions{nullptr}, input_names, &tensor, 1, output_names, 4);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

        const int64_t k = out[1].GetTensorTypeAndShapeInfo().GetShape()[0];  // number of objects, may be 0
        const float* boxes = out[0].GetTensorData<float>();
        const float* scores = out[1].GetTensorData<float>();
        const uint8_t* masks = out[2].GetTensorData<uint8_t>();
        const cv::Mat mask(SIZE, SIZE, CV_8U, const_cast<uint8_t*>(out[3].GetTensorData<uint8_t>()));

        // 4. Print the objects, boxes in pixels of the original image
        const double sx = double(grey.cols) / SIZE, sy = double(grey.rows) / SIZE;
        std::printf("%s: %lld object(s), %.1f ms on %s\n", image_path.c_str(), static_cast<long long>(k), ms, device);
        std::vector<cv::Rect> rects;
        for (int64_t i = 0; i < k; ++i) {
            const float* b = boxes + 4 * i;
            const cv::Mat object_mask(SIZE, SIZE, CV_8U, const_cast<uint8_t*>(masks + i * SIZE * SIZE));
            rects.emplace_back(cv::Point(cvRound(b[0] * sx), cvRound(b[1] * sy)),
                               cv::Point(cvRound(b[2] * sx), cvRound(b[3] * sy)));
            std::printf("  gas %.2f  box (%d, %d) - (%d, %d)  %d px\n", scores[i], rects.back().x, rects.back().y,
                        rects.back().br().x, rects.back().br().y, cv::countNonZero(object_mask));
        }

        // 5. Draw: gas in red, one yellow box and "gas <confidence>" per object
        cv::Mat view, red, gas;
        cv::cvtColor(grey, view, cv::COLOR_GRAY2BGR);
        cv::addWeighted(view, 0.5, cv::Mat(view.size(), view.type(), cv::Scalar(0, 0, 255)), 0.5, 0, red);
        cv::resize(mask, gas, grey.size(), 0, 0, cv::INTER_NEAREST);
        red.copyTo(view, gas);
        for (int64_t i = 0; i < k; ++i) {
            char text[32];
            std::snprintf(text, sizeof text, "gas %.2f", scores[i]);
            cv::rectangle(view, rects[i], cv::Scalar(0, 255, 255), 2);
            cv::putText(view, text, cv::Point(rects[i].x, std::max(rects[i].y - 6, 12)), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                        cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
        }
        cv::imwrite(out_path, view);
        std::printf("saved %s\n", out_path.c_str());
    } catch (const Ort::Exception& e) {
        std::fprintf(stderr, "ONNX Runtime error: %s\n", e.what());
        return 1;
    }
    return 0;
}
