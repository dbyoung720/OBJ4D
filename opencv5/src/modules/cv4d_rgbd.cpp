//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_rgbd.cpp   (模块: rgbd —— LINE-MOD 模板匹配)
//------------------------------------------------------------------------------
//  包含：
//    · OcvFeatureVector / OcvTemplateVector / OcvMatchVector   容器
//    · OcvModality            ColorGradient / DepthNormal 的统一壳
//    · OcvLinemodDetector     模板训练（addTemplate）与匹配（match）
//    · Linemod_Colormap / Linemod_DrawFeatures
//
//  【Modality 参数约定】
//    Modality 是一个抽象基类，各派生类字段完全不同。为了不在 Delphi 侧
//    为每个派生类生成一整套接口，这里统一用"参数袋"访问：
//        GetD(id) / SetD(id)  —— double 字段
//        GetI(id) / SetI(id)  —— 整数字段（num_features 用这个）
//    id 常量定义在 cvtype.pas：
//        ColorGradient : 0 weak_threshold, 1 num_features, 2 strong_threshold
//        DepthNormal   : 0 distance_threshold, 1 difference_threshold,
//                        2 num_features, 3 extract_threshold
//    id 与当前对象类型不匹配时返回 0 / 忽略写入，不抛异常。
//==============================================================================
#include "../common/ocv_common.h"

#include <opencv2/rgbd/linemod.hpp>

#include <vector>

using namespace cv4d;

namespace cv4d
{

//------------------------------------------------------------------------------
//  POD：与 Delphi 侧的 record 一一对应（保持 C 布局）
//------------------------------------------------------------------------------
struct OcvLinemodFeature
{
    int x;
    int y;
    int label;
};

struct OcvLinemodTemplate
{
    int width;
    int height;
    int pyramidLevel;
    int featureCount;
};

struct OcvLinemodMatch
{
    int         x;
    int         y;
    float       similarity;
    const char* classId;     // 指向容器内部字符串，容器不修改则一直有效
    int         templateId;
};

//==============================================================================
//  Feature 容器：vector<OcvLinemodFeature>
//    vtable: 0..5 同 OcvVectorBase, 6 AddFeature
//==============================================================================
class OcvFeatureVector : public OcvVectorBase<OcvLinemodFeature>
{
public:
    virtual void __cdecl AddFeature(int x, int y, int label)
    {
        OcvLinemodFeature f;
        f.x = x; f.y = y; f.label = label;
        v.push_back(f);
    }
};

//==============================================================================
//  Template 容器：vector<cv::linemod::Template>
//    vtable: 0 GetCount 1 Clear 2 AddTemplate 3 GetAt 4 GetFeature
//==============================================================================
class OcvTemplateVector
{
public:
    std::vector<cv::linemod::Template> v;

    virtual int __cdecl GetCount() { return static_cast<int>(v.size()); }

    virtual void __cdecl Clear() { v.clear(); }

    /// 追加一个模板；features 可为 nil（则模板无特征点）
    virtual void __cdecl AddTemplate(int width, int height, int pyramidLevel,
                                     OcvFeatureVector* features)
    {
        cv::linemod::Template t;
        t.width = width;
        t.height = height;
        t.pyramid_level = pyramidLevel;
        if (features)
        {
            t.features.reserve(features->v.size());
            for (size_t i = 0; i < features->v.size(); ++i)
            {
                const OcvLinemodFeature& f = features->v[i];
                t.features.push_back(cv::linemod::Feature(f.x, f.y, f.label));
            }
        }
        v.push_back(t);
    }

    /// 取第 index 个模板的概要（不含特征点明细）
    virtual void __cdecl GetAt(int index, OcvLinemodTemplate* dst)
    {
        if (!dst) return;
        dst->width = dst->height = dst->pyramidLevel = dst->featureCount = 0;
        if (index < 0 || index >= static_cast<int>(v.size())) return;
        const cv::linemod::Template& t = v[index];
        dst->width        = t.width;
        dst->height       = t.height;
        dst->pyramidLevel = t.pyramid_level;
        dst->featureCount = static_cast<int>(t.features.size());
    }

    /// 取某个模板里的单个特征点
    virtual void __cdecl GetFeature(int templateIndex, int featureIndex, OcvLinemodFeature* dst)
    {
        if (!dst) return;
        dst->x = dst->y = dst->label = 0;
        if (templateIndex < 0 || templateIndex >= static_cast<int>(v.size())) return;
        const cv::linemod::Template& t = v[templateIndex];
        if (featureIndex < 0 || featureIndex >= static_cast<int>(t.features.size())) return;
        dst->x     = t.features[featureIndex].x;
        dst->y     = t.features[featureIndex].y;
        dst->label = t.features[featureIndex].label;
    }

    void __cdecl DestroySelf() { delete this; }
};

//==============================================================================
//  Match 容器：vector<cv::linemod::Match>
//    vtable: 0 GetCount 1 Clear 2 AddMatch 3 GetAt
//==============================================================================
class OcvMatchVector
{
public:
    std::vector<cv::linemod::Match> v;

    virtual int __cdecl GetCount() { return static_cast<int>(v.size()); }

    virtual void __cdecl Clear() { v.clear(); }

    virtual void __cdecl AddMatch(int x, int y, float similarity,
                                  const char* classId, int templateId)
    {
        v.push_back(cv::linemod::Match(x, y, similarity,
                                       std::string(classId ? classId : ""), templateId));
    }

    virtual void __cdecl GetAt(int index, OcvLinemodMatch* dst)
    {
        if (!dst) return;
        dst->x = dst->y = dst->templateId = 0;
        dst->similarity = 0.0f;
        dst->classId = "";
        if (index < 0 || index >= static_cast<int>(v.size())) return;
        const cv::linemod::Match& m = v[index];
        dst->x          = m.x;
        dst->y          = m.y;
        dst->similarity = m.similarity;
        dst->classId    = m.class_id.c_str();
        dst->templateId = m.template_id;
    }

    void __cdecl DestroySelf() { delete this; }
};

//==============================================================================
//  Modality 壳
//    vtable: 0 Name 1 GetD 2 SetD 3 GetI 4 SetI
//==============================================================================
class OcvModality
{
public:
    cv::Ptr<cv::linemod::Modality> p;

    OcvModality() {}
    OcvModality(const cv::Ptr<cv::linemod::Modality>& m) : p(m) {}

    virtual const char* __cdecl Name()
    {
        if (!p) return "";
        CV4D_TRY
            return cv4d::TmpStr(std::string(p->name()));
        CV4D_CATCH
        return "";
    }

    virtual double __cdecl GetD(int id)
    {
        if (!p) return 0;
        CV4D_TRY
            cv::Ptr<cv::linemod::ColorGradient> cg =
                p.dynamicCast<cv::linemod::ColorGradient>();
            if (cg)
            {
                if (id == 0) return cg->weak_threshold;
                if (id == 2) return cg->strong_threshold;
                return 0;
            }
            cv::Ptr<cv::linemod::DepthNormal> dn =
                p.dynamicCast<cv::linemod::DepthNormal>();
            if (dn)
            {
                if (id == 0) return dn->distance_threshold;
                if (id == 1) return dn->difference_threshold;
                if (id == 3) return dn->extract_threshold;
                return 0;
            }
            return 0;
        CV4D_CATCH
        return 0;
    }

    virtual void __cdecl SetD(int id, double v)
    {
        if (!p) return;
        CV4D_TRY
            cv::Ptr<cv::linemod::ColorGradient> cg =
                p.dynamicCast<cv::linemod::ColorGradient>();
            if (cg)
            {
                if (id == 0) cg->weak_threshold   = static_cast<float>(v);
                if (id == 2) cg->strong_threshold = static_cast<float>(v);
                return;
            }
            cv::Ptr<cv::linemod::DepthNormal> dn =
                p.dynamicCast<cv::linemod::DepthNormal>();
            if (dn)
            {
                if (id == 0) dn->distance_threshold   = static_cast<int>(v);
                if (id == 1) dn->difference_threshold = static_cast<int>(v);
                if (id == 3) dn->extract_threshold    = static_cast<int>(v);
                return;
            }
        CV4D_CATCH
    }

    virtual int __cdecl GetI(int id)
    {
        if (!p) return 0;
        CV4D_TRY
            cv::Ptr<cv::linemod::ColorGradient> cg =
                p.dynamicCast<cv::linemod::ColorGradient>();
            if (cg)
                return (id == 1) ? static_cast<int>(cg->num_features) : 0;
            cv::Ptr<cv::linemod::DepthNormal> dn =
                p.dynamicCast<cv::linemod::DepthNormal>();
            if (dn)
                return (id == 2) ? static_cast<int>(dn->num_features) : 0;
            return 0;
        CV4D_CATCH
        return 0;
    }

    virtual void __cdecl SetI(int id, int v)
    {
        if (!p) return;
        CV4D_TRY
            cv::Ptr<cv::linemod::ColorGradient> cg =
                p.dynamicCast<cv::linemod::ColorGradient>();
            if (cg)
            {
                if (id == 1) cg->num_features = static_cast<size_t>(v > 0 ? v : 0);
                return;
            }
            cv::Ptr<cv::linemod::DepthNormal> dn =
                p.dynamicCast<cv::linemod::DepthNormal>();
            if (dn)
            {
                if (id == 2) dn->num_features = static_cast<size_t>(v > 0 ? v : 0);
                return;
            }
        CV4D_CATCH
    }

    void __cdecl DestroySelf() { delete this; }
};

//==============================================================================
//  Modality 容器：vector<OcvModality*>（Detector 构造时用）
//    vtable: 0..5 同 OcvVectorBase, 6 AddModality
//  注意：容器接管元素所有权，AddModality 过的对象不要再单独 DestroyOcvModality。
//==============================================================================
class OcvModalityVector : public OcvVectorBase<OcvModality*>
{
public:
    virtual void __cdecl AddModality(OcvModality* m) { v.push_back(m); }

    void __cdecl DestroySelf()
    {
        for (size_t i = 0; i < v.size(); ++i) delete v[i];
        v.clear();
        delete this;
    }
};

//==============================================================================
//  Detector
//    vtable: 0 Match 1 AddTemplate 2 AddSyntheticTemplate
//            3 GetT 4 PyramidLevels 5 NumTemplates 6 NumTemplatesOf
//            7 NumClasses 8 ClassIds 9 GetTemplates 10 ReadClasses 11 WriteClasses
//==============================================================================
class OcvLinemodDetector
{
public:
    cv::Ptr<cv::linemod::Detector> d;

    OcvLinemodDetector()
    {
        CV4D_TRY
            d = cv::makePtr<cv::linemod::Detector>();
        CV4D_CATCH
    }

    OcvLinemodDetector(const cv::Ptr<cv::linemod::Detector>& det) : d(det) {}

    virtual void __cdecl Match(OcvMatVector* sources, float threshold,
                               OcvMatchVector* matches,
                               OcvStringVector* classIds,
                               OcvMatVector* quantized)
    {
        if (!d || !sources || !matches) return;
        CV4D_TRY
            std::vector<cv::Mat> srcs;
            srcs.reserve(sources->v.size());
            for (size_t i = 0; i < sources->v.size(); ++i)
                if (sources->v[i]) srcs.push_back(M(sources->v[i]));

            std::vector<std::string> ids;
            if (classIds)
            {
                ids.reserve(classIds->v.size());
                for (size_t i = 0; i < classIds->v.size(); ++i)
                    ids.push_back(classIds->v[i]);
            }

            std::vector<cv::linemod::Match> out;
            if (quantized)
            {
                std::vector<cv::Mat> qs;
                d->match(srcs, threshold, out, ids, qs);
                for (size_t i = 0; i < qs.size(); ++i)
                    quantized->AddMat(new OcvMat(qs[i]));
            }
            else
            {
                d->match(srcs, threshold, out, ids);
            }

            matches->v = out;
        CV4D_CATCH
    }

    /// 训练一个模板；返回模板编号，失败返回 -1
    virtual int __cdecl AddTemplate(OcvMatVector* sources, const char* classId,
                                    OcvMat* mask, OcvRect* bbox)
    {
        if (!d || !sources || !classId) return -1;
        CV4D_TRY
            std::vector<cv::Mat> srcs;
            srcs.reserve(sources->v.size());
            for (size_t i = 0; i < sources->v.size(); ++i)
                if (sources->v[i]) srcs.push_back(M(sources->v[i]));

            cv::Rect r(0, 0, 0, 0);
            int id = d->addTemplate(srcs, std::string(classId),
                                    mask ? M(mask) : cv::Mat(), &r);
            if (bbox) { bbox->x = r.x; bbox->y = r.y; bbox->width = r.width; bbox->height = r.height; }
            return id;
        CV4D_CATCH
        return -1;
    }

    /// 用外部算好的模板数组注册（例如从 yml 反序列化后）
    virtual int __cdecl AddSyntheticTemplate(OcvTemplateVector* templates, const char* classId)
    {
        if (!d || !templates || !classId) return -1;
        CV4D_TRY
            return d->addSyntheticTemplate(templates->v, std::string(classId));
        CV4D_CATCH
        return -1;
    }

    virtual int __cdecl GetT(int pyramidLevel)
    {
        if (!d) return 0;
        CV4D_TRY
            return d->getT(pyramidLevel);
        CV4D_CATCH
        return 0;
    }

    virtual int __cdecl PyramidLevels()
    {
        if (!d) return 0;
        CV4D_TRY
            return d->pyramidLevels();
        CV4D_CATCH
        return 0;
    }

    virtual int __cdecl NumTemplates()
    {
        if (!d) return 0;
        CV4D_TRY
            return d->numTemplates();
        CV4D_CATCH
        return 0;
    }

    virtual int __cdecl NumTemplatesOf(const char* classId)
    {
        if (!d || !classId) return 0;
        CV4D_TRY
            return d->numTemplates(std::string(classId));
        CV4D_CATCH
        return 0;
    }

    virtual int __cdecl NumClasses()
    {
        if (!d) return 0;
        CV4D_TRY
            return d->numClasses();
        CV4D_CATCH
        return 0;
    }

    virtual void __cdecl ClassIds(OcvStringVector* dst)
    {
        if (!d || !dst) return;
        CV4D_TRY
            std::vector<std::string> ids = d->classIds();
            dst->v.clear();
            dst->v.reserve(ids.size());
            for (size_t i = 0; i < ids.size(); ++i) dst->v.push_back(ids[i]);
        CV4D_CATCH
    }

    virtual void __cdecl GetTemplates(const char* classId, int templateId,
                                      OcvTemplateVector* dst)
    {
        if (!d || !classId || !dst) return;
        CV4D_TRY
            const std::vector<cv::linemod::Template>& ts =
                d->getTemplates(std::string(classId), templateId);
            dst->v = ts;
        CV4D_CATCH
    }

    virtual int __cdecl ReadClasses(OcvStringVector* classIds, const char* format)
    {
        if (!d || !classIds) return 0;
        CV4D_TRY
            std::vector<std::string> ids;
            ids.reserve(classIds->v.size());
            for (size_t i = 0; i < classIds->v.size(); ++i) ids.push_back(classIds->v[i]);
            d->readClasses(ids, std::string(format ? format : "templates_%s.yml.gz"));
            return static_cast<int>(d->numClasses());
        CV4D_CATCH
        return -1;
    }

    virtual int __cdecl WriteClasses(const char* format)
    {
        if (!d) return 0;
        CV4D_TRY
            d->writeClasses(std::string(format ? format : "templates_%s.yml.gz"));
            return 1;
        CV4D_CATCH
        return 0;
    }

    void __cdecl DestroySelf() { delete this; }
};

} // namespace cv4d

//==============================================================================
//  C 导出：工厂与自由函数
//==============================================================================
extern "C"
{

CV4D_API OcvFeatureVector* __cdecl CreateOcvFeatureVector()
{
    CV4D_TRY return new OcvFeatureVector(); CV4D_CATCH
    return nullptr;
}

CV4D_API OcvTemplateVector* __cdecl CreateOcvTemplateVector()
{
    CV4D_TRY return new OcvTemplateVector(); CV4D_CATCH
    return nullptr;
}

CV4D_API OcvMatchVector* __cdecl CreateOcvMatchVector()
{
    CV4D_TRY return new OcvMatchVector(); CV4D_CATCH
    return nullptr;
}

CV4D_API OcvModalityVector* __cdecl CreateOcvModalityVector()
{
    CV4D_TRY return new OcvModalityVector(); CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvFeatureVector(OcvFeatureVector* p)
{
    if (p) p->OcvFeatureVector::DestroySelf();
}

CV4D_API void __cdecl DestroyOcvTemplateVector(OcvTemplateVector* p)
{
    if (p) p->DestroySelf();
}

CV4D_API void __cdecl DestroyOcvMatchVector(OcvMatchVector* p)
{
    if (p) p->DestroySelf();
}

CV4D_API void __cdecl DestroyOcvModalityVector(OcvModalityVector* p)
{
    if (p) p->OcvModalityVector::DestroySelf();
}

CV4D_API void __cdecl DestroyOcvModality(OcvModality* p)
{
    if (p) p->OcvModality::DestroySelf();
}

CV4D_API void __cdecl DestroyOcvLinemodDetector(OcvLinemodDetector* p)
{
    if (p) p->OcvLinemodDetector::DestroySelf();
}

CV4D_API OcvModality* __cdecl CreateOcvModality(const char* modalityType)
{
    if (!modalityType) return nullptr;
    CV4D_TRY
        cv::Ptr<cv::linemod::Modality> m =
            cv::linemod::Modality::create(std::string(modalityType));
        if (!m) { cv4d::SetError("cv4d: Modality::create failed (unknown modality type)"); return nullptr; }
        return new OcvModality(m);
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvModality* __cdecl CreateOcvColorGradient(double weakThreshold,
                                                     int numFeatures,
                                                     double strongThreshold)
{
    CV4D_TRY
        cv::Ptr<cv::linemod::Modality> m =
            cv::linemod::ColorGradient::create(static_cast<float>(weakThreshold),
                                               static_cast<size_t>(numFeatures > 0 ? numFeatures : 0),
                                               static_cast<float>(strongThreshold));
        return new OcvModality(m);
    CV4D_CATCH
    return nullptr;
}

CV4D_API OcvModality* __cdecl CreateOcvDepthNormal(int distanceThreshold,
                                                   int differenceThreshold,
                                                   int numFeatures,
                                                   int extractThreshold)
{
    CV4D_TRY
        cv::Ptr<cv::linemod::Modality> m =
            cv::linemod::DepthNormal::create(distanceThreshold, differenceThreshold,
                                             static_cast<size_t>(numFeatures > 0 ? numFeatures : 0),
                                             extractThreshold);
        return new OcvModality(m);
    CV4D_CATCH
    return nullptr;
}

/// modalities 里每个元素都是 OcvModality；T_pyramid 为每层采样步长
CV4D_API OcvLinemodDetector* __cdecl CreateOcvLinemodDetector(OcvModalityVector* modalities,
                                                             OcvIntVector* tPyramid)
{
    CV4D_TRY
        cv::Ptr<cv::linemod::Detector> det;
        if (modalities && tPyramid && !modalities->v.empty() && !tPyramid->v.empty())
        {
            std::vector<cv::Ptr<cv::linemod::Modality> > mods;
            mods.reserve(modalities->v.size());
            for (size_t i = 0; i < modalities->v.size(); ++i)
                if (modalities->v[i]) mods.push_back(modalities->v[i]->p);

            std::vector<int> ts = tPyramid->v;
            det = cv::makePtr<cv::linemod::Detector>(mods, ts);
        }
        else
        {
            det = cv::makePtr<cv::linemod::Detector>();   // 空构造，留给 ReadClasses
        }
        return new OcvLinemodDetector(det);
    CV4D_CATCH
    return nullptr;
}

} // extern "C"

//==============================================================================
//  OcvLinemod : Linemod 模块的纯函数集合
//    Delphi 端 OcvLinemod 类的方法顺序必须与下面完全一致！
//==============================================================================
class OcvLinemod
{
public:
    virtual void __cdecl Colormap(OcvMat* quantized, OcvMat* dst)
    {
        if (!quantized || !dst) return;
        CV4D_TRY
            cv::linemod::colormap(M(quantized), M(dst));
        CV4D_CATCH
    }
    virtual void __cdecl DrawFeatures(OcvMat* img, OcvTemplateVector* templates,
                                           int x, int y, int size
    )
    {
        if (!img || !templates) return;
        CV4D_TRY
            cv::linemod::drawFeatures(M(img), templates->v, cv::Point2i(x, y), size);
        CV4D_CATCH
    }
};

//------------------------------------------------------------------------------
// 单例工厂
//------------------------------------------------------------------------------
CV4D_API OcvLinemod* __cdecl CreateOcvLinemod()
{
    static OcvLinemod* inst = new OcvLinemod();
    return inst;
}

// OcvLinemod 无状态且进程级共享，无需释放
CV4D_API void __cdecl DestroyOcvLinemod(OcvLinemod* p)
{
    (void)p;
}
