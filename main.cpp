#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

#include <fstream>

#include "BoxDrawer.hpp"

using namespace cv;
using namespace dnn;

namespace {
    bool windowClosed(const std::string &windowTitle) {
        return getWindowProperty(windowTitle, WND_PROP_VISIBLE) < 1;
    }

    std::vector<std::string> getClassNames(const std::string &file) {
        std::vector<std::string> classNames;
        std::ifstream ifs(file.c_str());
        std::string line;
        while (getline(ifs, line)) {
            classNames.emplace_back(line);
        }

        return classNames;
    }
}

int main() {
    Net net = readNetFromONNX("data/yolo12n.onnx");
    net.setPreferableBackend(DNN_BACKEND_OPENCV);
    net.setPreferableTarget(DNN_TARGET_CPU);

    VideoCapture cap(0);
    if (!cap.isOpened()) return -1;

    std::string windowName{"ONNX Object Detection"};
    namedWindow(windowName);

    float confThreshold = 0.5f;
    float nmsThreshold = 0.4f;
    Size inputSize(640, 640);

    const auto classNames = getClassNames("data/coco.names");
    BoxDrawer drawer(classNames, confThreshold, nmsThreshold);

    Mat frame, blob;

    while (cap.read(frame)) {
        // --- Square padding ---
        int length = std::max(frame.rows, frame.cols);
        Mat square = Mat::zeros(length, length, CV_8UC3);
        frame.copyTo(square(Rect(0, 0, frame.cols, frame.rows)));

        // --- Preprocess ---
        blobFromImage(square, blob, 1 / 255.0, inputSize, Scalar(), true, false);
        net.setInput(blob);

        // --- Inference ---
        Mat output = net.forward();


        // YOLO output → 2D rows of detections
        output = output.reshape(1, output.size[1]).t();

        std::vector<int> classIds;
        std::vector<float> confidences;
        std::vector<Rect> boxes;

        for (int i = 0; i < output.rows; ++i) {
            Mat scores = output.row(i).colRange(4, output.cols);

            Point classId;
            double confidence;
            minMaxLoc(scores, nullptr, &confidence, nullptr, &classId);

            if (confidence < confThreshold) continue;

            const float cx = output.at<float>(i, 0);
            const float cy = output.at<float>(i, 1);
            const float w = output.at<float>(i, 2);
            const float h = output.at<float>(i, 3);

            boxes.emplace_back(
                static_cast<int>(cx - w / 2),
                static_cast<int>(cy - h / 2),
                static_cast<int>(w),
                static_cast<int>(h));

            confidences.emplace_back(static_cast<float>(confidence));
            classIds.emplace_back(classId.x);
        }

        // --- Draw ---
        drawer.draw(frame, classIds, confidences, boxes);

        // Display the frame
        imshow(windowName, frame);

        // Break if the user presses 'q' or exits app
        const auto key = waitKey(1) == 'q';
        if (windowClosed(windowName) || key) {
            break;
        }
    }

    return 0;
}
