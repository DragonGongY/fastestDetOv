#include "FastestDet.h"
#include <algorithm>
#include <chrono>
#include <cmath>

// 类别标签
static const char* class_names[] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
};

// TargetBox 实现
float TargetBox::area() const
{
    return GetWidth() * GetHeight();
}

float TargetBox::GetWidth() const
{
    return (x2 - x1);
}

float TargetBox::GetHeight() const
{
    return (y2 - y1);
}

// FastestDet 实现
FastestDet::FastestDet()
    : input_width_(352), input_height_(352), thresh_(0.65), initialized_(false)
{
}

FastestDet::~FastestDet()
{
}

bool FastestDet::Init(const std::string& model_xml, const std::string& model_bin)
{
    try {
        model_ = core_.read_model(model_xml, model_bin);
        compiled_model_ = core_.compile_model(model_, "AUTO");
        infer_request_ = compiled_model_.create_infer_request();
        initialized_ = true;
        return true;
    } catch (const std::exception& e) {
        return false;
    }
}

DetectionResult FastestDet::Detect(const cv::Mat& image)
{
    DetectionResult result;
    result.inference_time_ms = 0.0;

    if (!initialized_ || image.empty()) {
        return result;
    }

    int img_width = image.cols;
    int img_height = image.rows;

    ov::Tensor input_tensor = infer_request_.get_input_tensor();
    Preprocess(image, input_tensor);

    auto start = std::chrono::high_resolution_clock::now();
    infer_request_.infer();
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double, std::milli> time = end - start;
    result.inference_time_ms = time.count();

    ov::Tensor output_tensor = infer_request_.get_output_tensor();
    result.boxes = Postprocess(output_tensor, img_width, img_height);

    return result;
}

void FastestDet::Preprocess(const cv::Mat& image, ov::Tensor& input_tensor)
{
    cv::Mat resized_img;
    cv::resize(image, resized_img, cv::Size(input_width_, input_height_));

    cv::Mat float_img;
    resized_img.convertTo(float_img, CV_32FC3, 1.0 / 255.0);

    float* input_data = input_tensor.data<float>();

    for (int c = 0; c < 3; ++c) {
        for (int h = 0; h < input_height_; ++h) {
            for (int w = 0; w < input_width_; ++w) {
                input_data[c * input_height_ * input_width_ + h * input_width_ + w] =
                    float_img.at<cv::Vec3f>(h, w)[c];
            }
        }
    }
}

std::vector<TargetBox> FastestDet::Postprocess(const ov::Tensor& output_tensor, int img_width, int img_height)
{
    std::vector<TargetBox> target_boxes;

    const float* output = output_tensor.data<float>();
    ov::Shape output_shape = output_tensor.get_shape();

    int out_c, out_h, out_w;
    if (output_shape.size() == 4) {
        out_c = output_shape[1];
        out_h = output_shape[2];
        out_w = output_shape[3];
    } else if (output_shape.size() == 3) {
        out_c = output_shape[0];
        out_h = output_shape[1];
        out_w = output_shape[2];
    } else {
        return target_boxes;
    }

    int class_num = GetClassNum();

    for (int h = 0; h < out_h; h++) {
        for (int w = 0; w < out_w; w++) {
            int obj_score_index = (0 * out_h * out_w) + (h * out_w) + w;
            float obj_score = output[obj_score_index];

            int category = 0;
            float max_score = 0.0f;
            for (int i = 0; i < class_num; i++) {
                int cls_score_index = ((5 + i) * out_h * out_w) + (h * out_w) + w;
                float cls_score = output[cls_score_index];
                if (cls_score > max_score) {
                    max_score = cls_score;
                    category = i;
                }
            }
            float score = std::pow(max_score, 0.4f) * std::pow(obj_score, 0.6f);

            if (score > thresh_) {
                int x_offset_index = (1 * out_h * out_w) + (h * out_w) + w;
                int y_offset_index = (2 * out_h * out_w) + (h * out_w) + w;
                int box_width_index = (3 * out_h * out_w) + (h * out_w) + w;
                int box_height_index = (4 * out_h * out_w) + (h * out_w) + w;

                float x_offset = Tanh(output[x_offset_index]);
                float y_offset = Tanh(output[y_offset_index]);
                float box_width = Sigmoid(output[box_width_index]);
                float box_height = Sigmoid(output[box_height_index]);

                float cx = (w + x_offset) / out_w;
                float cy = (h + y_offset) / out_h;

                int x1 = static_cast<int>((cx - box_width * 0.5) * img_width);
                int y1 = static_cast<int>((cy - box_height * 0.5) * img_height);
                int x2 = static_cast<int>((cx + box_width * 0.5) * img_width);
                int y2 = static_cast<int>((cy + box_height * 0.5) * img_height);

                target_boxes.push_back(TargetBox{x1, y1, x2, y2, category, score});
            }
        }
    }

    std::vector<TargetBox> nms_boxes;
    NMS(target_boxes, nms_boxes);

    return nms_boxes;
}

void FastestDet::NMS(std::vector<TargetBox>& src_boxes, std::vector<TargetBox>& dst_boxes)
{
    std::vector<int> picked;
    std::sort(src_boxes.begin(), src_boxes.end(),
              [](const TargetBox& a, const TargetBox& b) { return a.score > b.score; });

    for (size_t i = 0; i < src_boxes.size(); i++) {
        int keep = 1;
        for (size_t j = 0; j < picked.size(); j++) {
            float inter_area = IntersectionArea(src_boxes[i], src_boxes[picked[j]]);
            float union_area = src_boxes[i].area() + src_boxes[picked[j]].area() - inter_area;
            float IoU = inter_area / union_area;

            if (IoU > 0.45 && src_boxes[i].category == src_boxes[picked[j]].category) {
                keep = 0;
                break;
            }
        }

        if (keep) {
            picked.push_back(static_cast<int>(i));
        }
    }

    for (size_t i = 0; i < picked.size(); i++) {
        dst_boxes.push_back(src_boxes[picked[i]]);
    }
}

float FastestDet::IntersectionArea(const TargetBox& a, const TargetBox& b) const
{
    if (a.x1 > b.x2 || a.x2 < b.x1 || a.y1 > b.y2 || a.y2 < b.y1) {
        return 0.f;
    }

    float inter_width = std::min(a.x2, b.x2) - std::max(a.x1, b.x1);
    float inter_height = std::min(a.y2, b.y2) - std::max(a.y1, b.y1);

    return inter_width * inter_height;
}

float FastestDet::Sigmoid(float x)
{
    return 1.0f / (1.0f + std::exp(-x));
}

float FastestDet::Tanh(float x)
{
    return 2.0f / (1.0f + std::exp(-2 * x)) - 1;
}

const char* FastestDet::GetClassName(int index)
{
    if (index >= 0 && index < GetClassNum()) {
        return class_names[index];
    }
    return "unknown";
}

int FastestDet::GetClassNum()
{
    return sizeof(class_names) / sizeof(class_names[0]);
}

void FastestDet::SetThreshold(float thresh)
{
    thresh_ = thresh;
}

float FastestDet::GetThreshold() const
{
    return thresh_;
}

void FastestDet::SetInputSize(int width, int height)
{
    input_width_ = width;
    input_height_ = height;
}
