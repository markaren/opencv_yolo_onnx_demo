
#ifndef ONNX_DEMO_BOXDRAWER_HPP
#define ONNX_DEMO_BOXDRAWER_HPP

#include <vector>
#include <string>

#include <opencv2/dnn.hpp>

class BoxDrawer {
public:
    BoxDrawer(const std::vector<std::string>& classNames, float confThreshold, float nmsThreshold)
        : confThreshold(confThreshold),
          nmsThreshold(nmsThreshold),
          classNames(classNames) {
    }

    void draw(cv::Mat &frame, const std::vector<int> &classIds,
              const std::vector<float> &confidences,
              const std::vector<cv::Rect> &boxes) const {

        // Non-maximum suppression to remove redundant overlapping boxes
        std::vector<int> indices;
        cv::dnn::NMSBoxes(boxes, confidences, confThreshold, nmsThreshold, indices);

        for (const int idx: indices) {
            const cv::Rect &box = boxes[idx];
            drawPred(classIds[idx], confidences[idx], box.x, box.y, box.x + box.width, box.y + box.height, frame,
                     classNames);
        }
    }

private:
    float confThreshold;
    float nmsThreshold;
    std::vector<std::string> classNames;

    static void drawPred(int classId, float conf, int left, int top, int right, int bottom, cv::Mat &frame,
                         const std::vector<std::string> &classNames) {
        rectangle(frame, cv::Point(left, top), cv::Point(right, bottom), cv::Scalar(255, 178, 50), 3);

        std::string label = std::format("{:.2f}", conf);
        if (!classNames.empty()) {
            CV_Assert(classId < classNames.size());
            label = classNames[classId] + ": " + label;
        }

        int baseLine;
        const auto labelSize = getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
        top = cv::max(top, labelSize.height);
        rectangle(frame, cv::Point(left, top - labelSize.height),
                  cv::Point(left + labelSize.width, top + baseLine), cv::Scalar::all(255), cv::FILLED);
        putText(frame, label, cv::Point(left, top), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
    }

};

#endif //ONNX_DEMO_BOXDRAWER_HPP