#include "FastestDet.h"
#include <iostream>
#include <opencv2/opencv.hpp>

int main()
{
    // 创建检测器
    FastestDet detector;

    // 初始化模型
    if (!detector.Init("FastestDet.onnx", "FastestDet.bin")) {
        std::cerr << "Failed to load model" << std::endl;
        return -1;
    }
    std::cout << "OpenVINO model load success..." << std::endl;

    // 加载图片
    cv::Mat img = cv::imread("3.jpg");
    if (img.empty()) {
        std::cerr << "Failed to load image: 3.jpg" << std::endl;
        return -1;
    }

    // 执行检测
    DetectionResult result = detector.Detect(img);

    // 打印检测结果
    std::cout << "Time:" << result.inference_time_ms << " ms" << std::endl;
    std::cout << "Detected " << result.boxes.size() << " objects" << std::endl;

    // 在图片上绘制检测结果
    for (const auto& box : result.boxes) {
        printf("x1:%d y1:%d x2:%d y2:%d  %s:%.2f%%\n",
               box.x1, box.y1, box.x2, box.y2,
               FastestDet::GetClassName(box.category), box.score * 100);

        // 绘制矩形框
        cv::rectangle(img, cv::Point(box.x1, box.y1), cv::Point(box.x2, box.y2),
                      cv::Scalar(0, 0, 255), 2);

        // 绘制类别标签
        std::string label = FastestDet::GetClassName(box.category);
        cv::putText(img, label, cv::Point(box.x1, box.y1 - 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.75, cv::Scalar(0, 255, 0), 2);
    }

    // 保存结果图片
    cv::imwrite("result.jpg", img);
    std::cout << "Result saved to result.jpg" << std::endl;

    return 0;
}
