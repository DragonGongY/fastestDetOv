#ifndef FASTESTDET_H
#define FASTESTDET_H

#include <vector>
#include <string>
#include <openvino/openvino.hpp>
#include <opencv2/opencv.hpp>

// 目标框结构
struct TargetBox
{
    int x1;
    int y1;
    int x2;
    int y2;
    int category;
    float score;

    float area() const;
    float GetWidth() const;
    float GetHeight() const;
};

// 检测结果结构
struct DetectionResult
{
    std::vector<TargetBox> boxes;
    double inference_time_ms;
};

class FastestDet
{
public:
    FastestDet();
    ~FastestDet();

    // 初始化模型
    bool Init(const std::string& model_xml, const std::string& model_bin);

    // 执行检测
    DetectionResult Detect(const cv::Mat& image);

    // 获取类别名称
    static const char* GetClassName(int index);
    static int GetClassNum();

    // 设置阈值
    void SetThreshold(float thresh);
    float GetThreshold() const;

    // 设置输入尺寸
    void SetInputSize(int width, int height);

private:
    // 预处理
    void Preprocess(const cv::Mat& image, ov::Tensor& input_tensor);

    // 后处理
    std::vector<TargetBox> Postprocess(const ov::Tensor& output_tensor, int img_width, int img_height);

    // NMS处理
    void NMS(std::vector<TargetBox>& src_boxes, std::vector<TargetBox>& dst_boxes);

    // 计算交集面积
    float IntersectionArea(const TargetBox& a, const TargetBox& b) const;

    // 激活函数
    static float Sigmoid(float x);
    static float Tanh(float x);

private:
    ov::Core core_;
    std::shared_ptr<ov::Model> model_;
    ov::CompiledModel compiled_model_;
    ov::InferRequest infer_request_;

    int input_width_;
    int input_height_;
    float thresh_;
    bool initialized_;
};

#endif // FASTESTDET_H
