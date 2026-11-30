//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_dnn.cpp   (模块: dnn 深度学习)
//------------------------------------------------------------------------------
//  内容:
//    * OcvDnnNet          —— cv::dnn::Net（底层网络：setInput / forward / 层信息）
//    * OcvDnnModel        —— cv::dnn::Model（高层模型：自带预处理 + predict）
//    * OcvDnnDetectionModel / OcvDnnClassificationModel /
//      OcvDnnSegmentationModel / OcvDnnKeypointsModel
//    * Dnn_BlobFromImage / BlobFromImages / ImagesFromBlob
//    * Dnn_ReadNet / ReadNetFromONNX / FromCaffe / FromTensorflow /
//      FromDarknet / FromTFLite / FromTorch / WriteTextGraph
//    * Dnn_NMSBoxes / NMSBoxesBatched / SoftNMSBoxes
//==============================================================================
#include "ocv_common.h"
#include <opencv2/dnn.hpp>

#ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

using namespace cv4d;

namespace {

// vector<cv::Mat>  <->  OcvMatVector
void MatsToVec(const std::vector<cv::Mat>& src, OcvMatVector* dst)
{
    if (!dst) return;
    for (size_t i = 0; i < dst->v.size(); ++i) delete dst->v[i];
    dst->v.clear();
    dst->v.reserve(src.size());
    for (size_t i = 0; i < src.size(); ++i)
        dst->v.push_back(new OcvMat(src[i]));
}

void StringsToVec(const std::vector<cv::String>& src, OcvStringVector* dst)
{
    if (!dst) return;
    dst->v.assign(src.begin(), src.end());
}

void IntsToVec(const std::vector<int>& src, OcvIntVector* dst)
{
    if (!dst) return;
    dst->v.assign(src.begin(), src.end());
}

std::vector<cv::String> VecToStrings(const OcvStringVector* src)
{
    std::vector<cv::String> r;
    if (!src) return r;
    r.reserve(src->v.size());
    for (size_t i = 0; i < src->v.size(); ++i) r.push_back(src->v[i]);
    return r;
}

std::vector<cv::Mat> MatsFromVec(const OcvMatVector* src)
{
    std::vector<cv::Mat> r;
    if (!src) return r;
    r.reserve(src->v.size());
    for (size_t i = 0; i < src->v.size(); ++i)
        r.push_back(src->v[i] ? src->v[i]->Native() : cv::Mat());
    return r;
}

} // anonymous namespace

//==============================================================================
//  OcvDnnNet : cv::dnn::Net
//==============================================================================
class OcvDnnNet
{
public:
    cv::dnn::Net net;

    void __cdecl DestroySelf() { delete this; }

    //--- 运行配置 ---------------------------------------------------------
    virtual void __cdecl SetPreferableBackend(int backendId)
    { CV4D_TRY net.setPreferableBackend(backendId); CV4D_CATCH }

    virtual void __cdecl SetPreferableTarget(int targetId)
    { CV4D_TRY net.setPreferableTarget(targetId); CV4D_CATCH }

    virtual void __cdecl EnableFusion(int fusion)
    { CV4D_TRY net.enableFusion(fusion != 0); CV4D_CATCH }

    virtual void __cdecl EnableWinograd(int useWinograd)
    { CV4D_TRY net.enableWinograd(useWinograd != 0); CV4D_CATCH }

    virtual int __cdecl IsEmpty()
    { CV4D_TRY return net.empty() ? 1 : 0; CV4D_CATCH return 1; }

    virtual void __cdecl FinalizeNet()
    { CV4D_TRY net.finalizeNet(); CV4D_CATCH }

    //--- 输入 -------------------------------------------------------------
    virtual void __cdecl SetInput(OcvMat* blob, const char* name,
                                  double scalefactor, OcvScalar mean)
    {
        CV4D_TRY
            if (!blob) return;
            net.setInput(M(blob), name ? name : "", scalefactor, To(mean));
        CV4D_CATCH
    }

    virtual void __cdecl SetInputsNames(OcvStringVector* names)
    { CV4D_TRY net.setInputsNames(VecToStrings(names)); CV4D_CATCH }

    virtual void __cdecl SetInputShape(const char* inputName, OcvIntVector* shape)
    {
        CV4D_TRY
            if (!shape) return;
            cv::MatShape s(shape->v.size(),
                           shape->v.empty() ? nullptr : shape->v.data());
            net.setInputShape(inputName ? inputName : "", s);
        CV4D_CATCH
    }

    //--- 前向 -------------------------------------------------------------
    // 返回新建的 OcvMat，调用方负责 DestroyOcvMat();
    virtual OcvMat* __cdecl Forward(const char* outputName)
    {
        CV4D_TRY
            cv::Mat r = net.forward(outputName ? outputName : "");
            return new OcvMat(r);
        CV4D_CATCH
        return nullptr;
    }

    // 指定多个输出层，结果写入 outBlobs（内部会先清空）
    virtual void __cdecl ForwardTo(OcvStringVector* outNames, OcvMatVector* outBlobs)
    {
        CV4D_TRY
            std::vector<cv::Mat> outs;
            net.forward(outs, VecToStrings(outNames));
            MatsToVec(outs, outBlobs);
        CV4D_CATCH
    }

    // 单输出层的 forward(OutputArrayOfArrays)
    virtual void __cdecl ForwardAll(OcvMatVector* outBlobs)
    {
        CV4D_TRY
            std::vector<cv::Mat> outs;
            net.forward(outs);
            MatsToVec(outs, outBlobs);
        CV4D_CATCH
    }

    //--- 层信息 -----------------------------------------------------------
    virtual int __cdecl GetLayerId(const char* layer)
    { CV4D_TRY return net.getLayerId(layer ? layer : ""); CV4D_CATCH return -1; }

    virtual void __cdecl GetLayerNames(OcvStringVector* dst)
    { CV4D_TRY StringsToVec(net.getLayerNames(), dst); CV4D_CATCH }

    virtual void __cdecl GetUnconnectedOutLayers(OcvIntVector* dst)
    { CV4D_TRY IntsToVec(net.getUnconnectedOutLayers(), dst); CV4D_CATCH }

    virtual void __cdecl GetUnconnectedOutLayersNames(OcvStringVector* dst)
    { CV4D_TRY StringsToVec(net.getUnconnectedOutLayersNames(), dst); CV4D_CATCH }

    virtual int __cdecl GetLayersCount(const char* layerType)
    { CV4D_TRY return net.getLayersCount(layerType ? layerType : ""); CV4D_CATCH return 0; }

    virtual void __cdecl GetLayerTypes(OcvStringVector* dst)
    {
        CV4D_TRY
            std::vector<cv::String> t;
            net.getLayerTypes(t);
            StringsToVec(t, dst);
        CV4D_CATCH
    }

    //--- 参数 -------------------------------------------------------------
    virtual void __cdecl SetParamMat(int layer, int numParam, OcvMat* blob)
    { CV4D_TRY if (blob) net.setParam(layer, numParam, M(blob)); CV4D_CATCH }

    virtual void __cdecl SetParamMatByName(const char* layerName, int numParam, OcvMat* blob)
    { CV4D_TRY if (blob && layerName) net.setParam(layerName, numParam, M(blob)); CV4D_CATCH }

    virtual void __cdecl GetParamMat(int layer, int numParam, OcvMat* dst)
    { CV4D_TRY if (dst) M(dst) = net.getParam(layer, numParam); CV4D_CATCH }

    //--- 诊断 -------------------------------------------------------------
    virtual const char* __cdecl Dump()
    { CV4D_TRY return TmpStr(net.dump()); CV4D_CATCH return ""; }

    virtual void __cdecl DumpToFile(const char* path)
    { CV4D_TRY if (path) net.dumpToFile(path); CV4D_CATCH }

    virtual void __cdecl DumpToPbtxt(const char* path)
    { CV4D_TRY if (path) net.dumpToPbtxt(path); CV4D_CATCH }

    virtual int __cdecl GetModelFormat()
    { CV4D_TRY return (int)net.getModelFormat(); CV4D_CATCH return -1; }

    // 总耗时（毫秒）
    virtual double __cdecl GetPerfProfileMs()
    {
        CV4D_TRY
            std::vector<double> timings;
            int64 total = net.getPerfProfile(timings);
            return (double)total * 1000.0 / cv::getTickFrequency();
        CV4D_CATCH
        return 0.0;
    }

    // 逐层耗时；timings 单位毫秒
    virtual double __cdecl GetPerfProfileEx(OcvDoubleVector* timings, OcvStringVector* names)
    {
        CV4D_TRY
            std::vector<double> t;
            int64 total = net.getPerfProfile(t);
            if (timings) timings->v.assign(t.begin(), t.end());
            if (names)
            {
                std::vector<cv::String> ln = net.getLayerNames();
                names->v.assign(ln.begin(), ln.end());
            }
            return (double)total * 1000.0 / cv::getTickFrequency();
        CV4D_CATCH
        return 0.0;
    }

    //--- LLM / KV Cache（OpenCV 5 新增）------------------------------------
    virtual void __cdecl EnableKVCache()  { CV4D_TRY net.enableKVCache();  CV4D_CATCH }
    virtual void __cdecl DisableKVCache() { CV4D_TRY net.disableKVCache(); CV4D_CATCH }
    virtual void __cdecl ResetKVCache()   { CV4D_TRY net.resetKVCache();   CV4D_CATCH }
    virtual void __cdecl ReserveKVCache(int maxSequenceLength)
    { CV4D_TRY net.reserveKVCache(maxSequenceLength); CV4D_CATCH }
};

//==============================================================================
//  OcvDnnModel : cv::dnn::Model
//==============================================================================
class OcvDnnModel
{
public:
    cv::dnn::Model model;

    OcvDnnModel(const char* model_, const char* config_)
        : model(model_ ? model_ : "", config_ ? config_ : "") {}

    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl SetInputSize(int width, int height)
    { CV4D_TRY model.setInputSize(cv::Size(width, height)); CV4D_CATCH }

    virtual void __cdecl SetInputMean(OcvScalar mean)
    { CV4D_TRY model.setInputMean(To(mean)); CV4D_CATCH }

    virtual void __cdecl SetInputScale(OcvScalar scale)
    { CV4D_TRY model.setInputScale(To(scale)); CV4D_CATCH }

    virtual void __cdecl SetInputCrop(int crop)
    { CV4D_TRY model.setInputCrop(crop != 0); CV4D_CATCH }

    virtual void __cdecl SetInputSwapRB(int swapRB)
    { CV4D_TRY model.setInputSwapRB(swapRB != 0); CV4D_CATCH }

    virtual void __cdecl SetOutputNames(OcvStringVector* outNames)
    { CV4D_TRY model.setOutputNames(VecToStrings(outNames)); CV4D_CATCH }

    virtual void __cdecl SetInputParams(double scale, int width, int height,
                                        OcvScalar mean, int swapRB, int crop)
    {
        CV4D_TRY
            model.setInputParams(scale, cv::Size(width, height), To(mean),
                                 swapRB != 0, crop != 0);
        CV4D_CATCH
    }

    virtual void __cdecl SetPreferableBackend(int backendId)
    { CV4D_TRY model.setPreferableBackend((cv::dnn::Backend)backendId); CV4D_CATCH }

    virtual void __cdecl SetPreferableTarget(int targetId)
    { CV4D_TRY model.setPreferableTarget((cv::dnn::Target)targetId); CV4D_CATCH }

    virtual void __cdecl EnableWinograd(int useWinograd)
    { CV4D_TRY model.enableWinograd(useWinograd != 0); CV4D_CATCH }

    // 预处理 + 前向，结果写入 outs
    virtual void __cdecl Predict(OcvMat* frame, OcvMatVector* outs)
    {
        CV4D_TRY
            std::vector<cv::Mat> r;
            model.predict(frame ? M(frame) : cv::noArray(), r);
            MatsToVec(r, outs);
        CV4D_CATCH
    }
};

//==============================================================================
//  OcvDnnClassificationModel
//==============================================================================
class OcvDnnClassificationModel
{
public:
    cv::dnn::ClassificationModel model;

    OcvDnnClassificationModel(const char* model_, const char* config_)
        : model(model_ ? model_ : "", config_ ? config_ : "") {}

    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl SetInputSize(int width, int height)
    { CV4D_TRY model.setInputSize(cv::Size(width, height)); CV4D_CATCH }

    virtual void __cdecl SetInputParams(double scale, int width, int height,
                                        OcvScalar mean, int swapRB, int crop)
    {
        CV4D_TRY
            model.setInputParams(scale, cv::Size(width, height), To(mean),
                                 swapRB != 0, crop != 0);
        CV4D_CATCH
    }

    virtual void __cdecl SetPreferableBackend(int backendId)
    { CV4D_TRY model.setPreferableBackend((cv::dnn::Backend)backendId); CV4D_CATCH }

    virtual void __cdecl SetPreferableTarget(int targetId)
    { CV4D_TRY model.setPreferableTarget((cv::dnn::Target)targetId); CV4D_CATCH }

    // 返回 classId，置信度写入 confOut
    virtual int __cdecl Classify(OcvMat* frame, double* confOut)
    {
        CV4D_TRY
            int   classId = -1;
            float conf    = 0.0f;
            model.classify(frame ? M(frame) : cv::noArray(), classId, conf);
            if (confOut) *confOut = (double)conf;
            return classId;
        CV4D_CATCH
        return -1;
    }
};

//==============================================================================
//  OcvDnnSegmentationModel
//==============================================================================
class OcvDnnSegmentationModel
{
public:
    cv::dnn::SegmentationModel model;

    OcvDnnSegmentationModel(const char* model_, const char* config_)
        : model(model_ ? model_ : "", config_ ? config_ : "") {}

    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl SetInputSize(int width, int height)
    { CV4D_TRY model.setInputSize(cv::Size(width, height)); CV4D_CATCH }

    virtual void __cdecl SetInputParams(double scale, int width, int height,
                                        OcvScalar mean, int swapRB, int crop)
    {
        CV4D_TRY
            model.setInputParams(scale, cv::Size(width, height), To(mean),
                                 swapRB != 0, crop != 0);
        CV4D_CATCH
    }

    virtual void __cdecl SetPreferableBackend(int backendId)
    { CV4D_TRY model.setPreferableBackend((cv::dnn::Backend)backendId); CV4D_CATCH }

    virtual void __cdecl SetPreferableTarget(int targetId)
    { CV4D_TRY model.setPreferableTarget((cv::dnn::Target)targetId); CV4D_CATCH }

    virtual void __cdecl Segment(OcvMat* frame, OcvMat* mask)
    {
        CV4D_TRY
            if (!mask) return;
            model.segment(frame ? M(frame) : cv::noArray(), M(mask));
        CV4D_CATCH
    }
};

//==============================================================================
//  OcvDnnKeypointsModel
//==============================================================================
class OcvDnnKeypointsModel
{
public:
    cv::dnn::KeypointsModel model;

    OcvDnnKeypointsModel(const char* model_, const char* config_)
        : model(model_ ? model_ : "", config_ ? config_ : "") {}

    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl SetInputSize(int width, int height)
    { CV4D_TRY model.setInputSize(cv::Size(width, height)); CV4D_CATCH }

    virtual void __cdecl SetInputParams(double scale, int width, int height,
                                        OcvScalar mean, int swapRB, int crop)
    {
        CV4D_TRY
            model.setInputParams(scale, cv::Size(width, height), To(mean),
                                 swapRB != 0, crop != 0);
        CV4D_CATCH
    }

    virtual void __cdecl SetPreferableBackend(int backendId)
    { CV4D_TRY model.setPreferableBackend((cv::dnn::Backend)backendId); CV4D_CATCH }

    virtual void __cdecl SetPreferableTarget(int targetId)
    { CV4D_TRY model.setPreferableTarget((cv::dnn::Target)targetId); CV4D_CATCH }

    // 结果写入 pts（OcvPoint2fVector）
    virtual void __cdecl Estimate(OcvMat* frame, double thresh, OcvPoint2fVector* pts)
    {
        CV4D_TRY
            std::vector<cv::Point2f> r =
                model.estimate(frame ? M(frame) : cv::noArray(), (float)thresh);
            if (!pts) return;
            pts->v.resize(r.size());
            for (size_t i = 0; i < r.size(); ++i) { pts->v[i].x = r[i].x; pts->v[i].y = r[i].y; }
        CV4D_CATCH
    }
};

//==============================================================================
//  OcvDnnDetectionModel
//==============================================================================
class OcvDnnDetectionModel
{
public:
    cv::dnn::DetectionModel model;

    OcvDnnDetectionModel(const char* model_, const char* config_)
        : model(model_ ? model_ : "", config_ ? config_ : "") {}

    void __cdecl DestroySelf() { delete this; }

    virtual void __cdecl SetInputSize(int width, int height)
    { CV4D_TRY model.setInputSize(cv::Size(width, height)); CV4D_CATCH }

    virtual void __cdecl SetInputParams(double scale, int width, int height,
                                        OcvScalar mean, int swapRB, int crop)
    {
        CV4D_TRY
            model.setInputParams(scale, cv::Size(width, height), To(mean),
                                 swapRB != 0, crop != 0);
        CV4D_CATCH
    }

    virtual void __cdecl SetPreferableBackend(int backendId)
    { CV4D_TRY model.setPreferableBackend((cv::dnn::Backend)backendId); CV4D_CATCH }

    virtual void __cdecl SetPreferableTarget(int targetId)
    { CV4D_TRY model.setPreferableTarget((cv::dnn::Target)targetId); CV4D_CATCH }

    virtual void __cdecl SetNmsAcrossClasses(int value)
    { CV4D_TRY model.setNmsAcrossClasses(value != 0); CV4D_CATCH }

    virtual int __cdecl GetNmsAcrossClasses()
    { CV4D_TRY return model.getNmsAcrossClasses() ? 1 : 0; CV4D_CATCH return 0; }

    // boxes 用 OcvRectVector，classIds / confidences 用内置 vector
    virtual void __cdecl Detect(OcvMat* frame, float confThreshold, float nmsThreshold,
                                OcvIntVector* classIds, OcvFloatVector* confidences,
                                OcvRectVector* boxes)
    {
        CV4D_TRY
            std::vector<int>    ids;
            std::vector<float>  confs;
            std::vector<cv::Rect> rects;
            model.detect(frame ? M(frame) : cv::noArray(), ids, confs, rects,
                         confThreshold, nmsThreshold);
            if (classIds)   classIds->v.assign(ids.begin(), ids.end());
            if (confidences) confidences->v.assign(confs.begin(), confs.end());
            if (boxes)
            {
                boxes->v.resize(rects.size());
                for (size_t i = 0; i < rects.size(); ++i) boxes->v[i] = From(rects[i]);
            }
        CV4D_CATCH
    }
};

//==============================================================================
//  工厂函数
//==============================================================================
CV4D_API OcvDnnNet* __cdecl CreateOcvDnnNet()
{
    CV4D_TRY return new OcvDnnNet(); CV4D_CATCH return nullptr;
}

CV4D_API void __cdecl DestroyOcvDnnNet(OcvDnnNet* p) { if (p) p->DestroySelf(); }

#define CV4D_DNN_MODEL_FACTORY(Name, Cls)                                          \
    CV4D_API Cls* __cdecl Create##Name(const char* modelFile, const char* config)   \
    {                                                                              \
        CV4D_TRY return new Cls(modelFile, config); CV4D_CATCH return nullptr;      \
    }                                                                              \
    CV4D_API void __cdecl Destroy##Name(Cls* p) { if (p) p->DestroySelf(); }

CV4D_DNN_MODEL_FACTORY(OcvDnnModel,             OcvDnnModel)
CV4D_DNN_MODEL_FACTORY(OcvDnnClassificationModel, OcvDnnClassificationModel)
CV4D_DNN_MODEL_FACTORY(OcvDnnSegmentationModel,  OcvDnnSegmentationModel)
CV4D_DNN_MODEL_FACTORY(OcvDnnKeypointsModel,     OcvDnnKeypointsModel)
CV4D_DNN_MODEL_FACTORY(OcvDnnDetectionModel,     OcvDnnDetectionModel)

#undef CV4D_DNN_MODEL_FACTORY

//==============================================================================
//  自由函数
//==============================================================================

// 把 NCHW blob 拆回图像列表，返回拆分出的数量

#define CV4D_DNN_READER(Name, Expr)                                                 \
    CV4D_API OcvDnnNet* __cdecl Dnn_##Name(const char* a, const char* b)            \
    {                                                                               \
        CV4D_TRY                                                                    \
            OcvDnnNet* p = new OcvDnnNet();                                         \
            p->net = Expr;                                                          \
            return p;                                                               \
        CV4D_CATCH                                                                  \
        return nullptr;                                                             \
    }

CV4D_DNN_READER(ReadNetFromONNX,
                cv::dnn::readNetFromONNX(a ? a : ""))
CV4D_DNN_READER(ReadNetFromTFLite,
                cv::dnn::readNetFromTFLite(a ? a : ""))

#undef CV4D_DNN_READER

//------------------------------------------------------------------------------
//  CUDA/cuDNN 可用性预检
//  背景：opencv_dnn5.dll 静态依赖 cudnn64_9.dll / cublas64_13.dll。
//        若这两个 DLL 存在但导不出 OpenCV 需要的符号（例如只放了 cuDNN 的
//        壳 DLL、缺少 cudnn_graph64_9 等子库），OpenCV 内部的 CUDA 探测会打印
//        "Invalid handle. Cannot load symbol cudnnGetVersion" 并直接结束进程，
//        调用方连 catch 的机会都没有。
//  对策：调用 dnn 后端枚举前先自己检查一遍符号，缺符号就跳过 OpenCV 探测，
//        直接返回确定可用的 OPENCV/CPU 组合。
//------------------------------------------------------------------------------
namespace
{
    bool CudnnLooksUsable()
    {
        static int cached = -1;
        if (cached >= 0) return cached != 0;

        const char* names[] = { "cudnn64_9.dll", "cudnn64_8.dll", "cudnn64_7.dll" };
        bool ok = true;                       // 没装 cuDNN 时为 true（OpenCV 会正常跳过）
        for (int i = 0; i < 3 && ok; ++i)
        {
            HMODULE h = ::LoadLibraryA(names[i]);
            if (!h) continue;                 // 找不到 -> 视为未安装，正常
            ok = (::GetProcAddress(h, "cudnnGetVersion") != nullptr)
              && (::GetProcAddress(h, "cudnnCreate")      != nullptr);
            ::FreeLibrary(h);
            break;                            // 只看第一个能加载到的
        }
        cached = ok ? 1 : 0;
        return ok;
    }
}

//------------------------------------------------------------------------------
//  NMS
//------------------------------------------------------------------------------

//==============================================================================
//  OcvDnn : Dnn 模块的纯函数集合
//    Delphi 端 OcvDnn 类的方法顺序必须与下面完全一致！
//==============================================================================
// ReadNet 返回 OcvDnnNet*，属于工厂性质，保持 C 导出
CV4D_API OcvDnnNet* __cdecl Dnn_ReadNet(const char* model, const char* config,
                                        const char* framework)
{
    CV4D_TRY
        OcvDnnNet* p = new OcvDnnNet();
        p->net = cv::dnn::readNet(model ? model : "",
                                  config ? config : "",
                                  framework ? framework : "");
        return p;
    CV4D_CATCH
    return nullptr;
}

class OcvDnn
{
public:
    virtual OcvMat* __cdecl BlobFromImage(OcvMat* image, double scalefactor,
                                           int width, int height, OcvScalar mean,
                                           int swapRB, int crop, int ddepth
    )
    {
        CV4D_TRY
            if (!image) return nullptr;
            cv::Mat blob = cv::dnn::blobFromImage(M(image), scalefactor,
                                                  cv::Size(width, height), To(mean),
                                                  swapRB != 0, crop != 0, ddepth);
            return new OcvMat(blob);
        CV4D_CATCH
        return nullptr;
    }
    virtual OcvMat* __cdecl BlobFromImages(OcvMatVector* images, double scalefactor,
                                            int width, int height, OcvScalar mean,
                                            int swapRB, int crop, int ddepth
    )
    {
        CV4D_TRY
            if (!images) return nullptr;
            std::vector<cv::Mat> v = MatsFromVec(images);
            if (v.empty()) return nullptr;
            cv::Mat blob = cv::dnn::blobFromImages(v, scalefactor,
                                                   cv::Size(width, height), To(mean),
                                                   swapRB != 0, crop != 0, ddepth);
            return new OcvMat(blob);
        CV4D_CATCH
        return nullptr;
    }
    virtual int __cdecl ImagesFromBlob(OcvMat* blob, OcvMatVector* images)
    {
        CV4D_TRY
            if (!blob) return 0;
            std::vector<cv::Mat> v;
            cv::dnn::imagesFromBlob(M(blob), v);
            MatsToVec(v, images);
            return (int)v.size();
        CV4D_CATCH
        return -1;
    }
    virtual const char* __cdecl GetAvailableBackends(OcvIntVector* backends,
                                                      OcvIntVector* targets
    )
    {
        CV4D_TRY
            if (!CudnnLooksUsable())
            {
                // cuDNN 装得不完整：绝不调用 OpenCV 的探测，直接给安全子集
                if (backends) { backends->v.clear(); backends->v.push_back((int)cv::dnn::DNN_BACKEND_OPENCV); }
                if (targets)  { targets->v.clear();  targets->v.push_back((int)cv::dnn::DNN_TARGET_CPU);     }
                return "1";
            }

            std::vector<std::pair<cv::dnn::Backend, cv::dnn::Target> > v =
                cv::dnn::getAvailableBackends();
            if (backends) { backends->v.clear(); backends->v.reserve(v.size()); }
            if (targets)  { targets->v.clear();  targets->v.reserve(v.size()); }
            for (size_t i = 0; i < v.size(); ++i)
            {
                if (backends) backends->v.push_back((int)v[i].first);
                if (targets)  targets->v.push_back((int)v[i].second);
            }
            return TmpStr(std::to_string(v.size()));
        CV4D_CATCH
        return "-1";
    }
    virtual void __cdecl NMSBoxes(OcvRectVector* bboxes, OcvFloatVector* scores,
                                   float scoreThreshold, float nmsThreshold,
                                   OcvIntVector* indices
    )
    {
        CV4D_TRY
            if (!bboxes || !scores) return;
            std::vector<cv::Rect> rects;
            rects.reserve(bboxes->v.size());
            for (size_t i = 0; i < bboxes->v.size(); ++i)
            {
                const OcvRect& r = bboxes->v[i];
                rects.push_back(cv::Rect(r.x, r.y, r.width, r.height));
            }
            std::vector<int> idx;
            cv::dnn::NMSBoxes(rects, scores->v, scoreThreshold, nmsThreshold, idx);
            if (indices) indices->v = idx;
        CV4D_CATCH
    }
    virtual void __cdecl NMSBoxesBatched(OcvRectVector* bboxes, OcvFloatVector* scores,
                                          OcvIntVector* classIds,
                                          float scoreThreshold, float nmsThreshold,
                                          OcvIntVector* indices
    )
    {
        CV4D_TRY
            if (!bboxes || !scores || !classIds) return;
            std::vector<cv::Rect> rects;
            rects.reserve(bboxes->v.size());
            for (size_t i = 0; i < bboxes->v.size(); ++i)
            {
                const OcvRect& r = bboxes->v[i];
                rects.push_back(cv::Rect(r.x, r.y, r.width, r.height));
            }
            std::vector<int> idx;
            cv::dnn::NMSBoxesBatched(rects, scores->v, classIds->v,
                                     scoreThreshold, nmsThreshold, idx);
            if (indices) indices->v = idx;
        CV4D_CATCH
    }
    virtual void __cdecl SoftNMSBoxes(OcvRectVector* bboxes, OcvFloatVector* scores,
                                       float scoreThreshold, float nmsThreshold,
                                       OcvIntVector* indices, int topK,
                                       float sigma, int method
    )
    {
        CV4D_TRY
            if (!bboxes || !scores) return;
            std::vector<cv::Rect> rects;
            rects.reserve(bboxes->v.size());
            for (size_t i = 0; i < bboxes->v.size(); ++i)
            {
                const OcvRect& r = bboxes->v[i];
                rects.push_back(cv::Rect(r.x, r.y, r.width, r.height));
            }
            std::vector<int>   idx;
            std::vector<float> updated;
            cv::dnn::softNMSBoxes(rects, scores->v, updated, scoreThreshold,
                                  nmsThreshold, idx, (size_t)topK, sigma,
                                  (cv::dnn::SoftNMSMethod)method);
            if (indices) indices->v = idx;
            scores->v = updated;
        CV4D_CATCH
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvDnn* __cdecl CreateOcvDnn()
{
    static OcvDnn* inst = new OcvDnn();
    return inst;
}

// OcvDnn 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvDnn(OcvDnn* p)
{
    (void)p;
}
