//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_ml.cpp   (模块: ml 机器学习)
//------------------------------------------------------------------------------
//  内容:
//    * OcvMlTrainData            —— cv::ml::TrainData
//    * OcvMlStatModel            —— cv::ml::StatModel（所有模型的基类）
//    * OcvMlSVM / OcvMlKNearest / OcvMlNormalBayes / OcvMlANNMLP /
//      OcvMlDTrees / OcvMlRTrees / OcvMlBoost / OcvMlEM / OcvMlLogisticRegression
//    * 各算法的 create / load 工厂
//
//  说明: 类与类之间的继承关系与 OpenCV 保持一致，
//        Delphi 端也用 class(基类) 承接，多出来的虚方法追加在尾部即可。
//==============================================================================
#include "ocv_common.h"
#include <opencv2/ml.hpp>

using namespace cv4d;

//==============================================================================
//  OcvMlTrainData
//==============================================================================
class OcvMlTrainData
{
public:
    cv::Ptr<cv::ml::TrainData> td;

    void __cdecl DestroySelf() { delete this; }

    virtual int  __cdecl GetNSamples() { CV4D_TRY return td->getNSamples(); CV4D_CATCH return 0; }
    virtual int  __cdecl GetNTrainSamples() { CV4D_TRY return td->getNTrainSamples(); CV4D_CATCH return 0; }
    virtual int  __cdecl GetNTestSamples() { CV4D_TRY return td->getNTestSamples(); CV4D_CATCH return 0; }
    virtual int  __cdecl GetNVars() { CV4D_TRY return td->getNVars(); CV4D_CATCH return 0; }
    virtual int  __cdecl GetLayout() { CV4D_TRY return td->getLayout(); CV4D_CATCH return 0; }

    virtual void __cdecl GetSamples(OcvMat* dst) { CV4D_TRY if (dst) M(dst) = td->getSamples(); CV4D_CATCH }
    virtual void __cdecl GetResponses(OcvMat* dst) { CV4D_TRY if (dst) M(dst) = td->getResponses(); CV4D_CATCH }
    virtual void __cdecl GetTrainSamples(OcvMat* dst) { CV4D_TRY if (dst) M(dst) = td->getTrainSamples(); CV4D_CATCH }
    virtual void __cdecl GetTrainResponses(OcvMat* dst) { CV4D_TRY if (dst) M(dst) = td->getTrainResponses(); CV4D_CATCH }
    virtual void __cdecl GetTestSamples(OcvMat* dst) { CV4D_TRY if (dst) M(dst) = td->getTestSamples(); CV4D_CATCH }
    virtual void __cdecl GetTestResponses(OcvMat* dst) { CV4D_TRY if (dst) M(dst) = td->getTestResponses(); CV4D_CATCH }

    virtual void __cdecl SetTrainTestSplit(int count, int shuffle)
    { CV4D_TRY td->setTrainTestSplit(count, shuffle != 0); CV4D_CATCH }

    virtual void __cdecl SetTrainTestSplitRatio(double ratio, int shuffle)
    { CV4D_TRY td->setTrainTestSplitRatio(ratio, shuffle != 0); CV4D_CATCH }

    virtual void __cdecl ShuffleTrainTest()
    { CV4D_TRY td->shuffleTrainTest(); CV4D_CATCH }
};

//==============================================================================
//  OcvMlStatModel（基类）
//==============================================================================
class OcvMlStatModel
{
public:
    cv::Ptr<cv::ml::StatModel> m;

    void __cdecl DestroySelf() { delete this; }

    //  0
    virtual int __cdecl TrainMat(OcvMat* samples, int layout, OcvMat* responses)
    {
        CV4D_TRY
            if (!m || !samples) return 0;
            return m->train(M(samples), layout,
                            responses ? M(responses) : cv::noArray()) ? 1 : 0;
        CV4D_CATCH
        return 0;
    }
    //  1
    virtual int __cdecl TrainData(OcvMlTrainData* data, int flags)
    {
        CV4D_TRY
            if (!m || !data || !data->td) return 0;
            return m->train(data->td, flags) ? 1 : 0;
        CV4D_CATCH
        return 0;
    }
    //  2
    virtual float __cdecl Predict(OcvMat* samples, OcvMat* results, int flags)
    {
        CV4D_TRY
            if (!m || !samples) return 0.0f;
            return m->predict(M(samples), results ? M(results) : cv::noArray(), flags);
        CV4D_CATCH
        return 0.0f;
    }
    //  3  训练集上的误差率
    virtual float __cdecl CalcError(OcvMat* samples, int layout, OcvMat* responses,
                                    OcvMat* respOut)
    {
        CV4D_TRY
            if (!m || !samples || !responses) return -1.0f;
            cv::Ptr<cv::ml::TrainData> td =
                cv::ml::TrainData::create(M(samples), layout, M(responses));
            return m->calcError(td, false, respOut ? M(respOut) : cv::noArray());
        CV4D_CATCH
        return -1.0f;
    }
    //  4
    virtual int __cdecl GetVarCount() { CV4D_TRY return m ? m->getVarCount() : 0; CV4D_CATCH return 0; }
    //  5
    virtual int __cdecl IsTrained() { CV4D_TRY return (m && m->isTrained()) ? 1 : 0; CV4D_CATCH return 0; }
    //  6
    virtual int __cdecl IsClassifier() { CV4D_TRY return (m && m->isClassifier()) ? 1 : 0; CV4D_CATCH return 0; }
    //  7
    virtual int __cdecl IsEmpty() { CV4D_TRY return (m && m->empty()) ? 1 : 0; CV4D_CATCH return 1; }
    //  8
    virtual void __cdecl Clear() { CV4D_TRY if (m) m->clear(); CV4D_CATCH }
    //  9
    virtual void __cdecl Save(const char* path) { CV4D_TRY if (m && path) m->save(path); CV4D_CATCH }
    // 10
    virtual const char* __cdecl GetDefaultName()
    { CV4D_TRY return TmpStr(m ? m->getDefaultName() : std::string()); CV4D_CATCH return ""; }
};

//==============================================================================
//  SVM
//==============================================================================
class OcvMlSVM : public OcvMlStatModel
{
public:
    void __cdecl DestroySelf() { delete this; }

    cv::Ptr<cv::ml::SVM> p() { return m.staticCast<cv::ml::SVM>(); }

    virtual int __cdecl GetType()      { CV4D_TRY return p()->getType(); CV4D_CATCH return 0; }
    virtual void __cdecl SetType(int v) { CV4D_TRY p()->setType(v); CV4D_CATCH }

    virtual double __cdecl GetGamma()      { CV4D_TRY return p()->getGamma(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetGamma(double v) { CV4D_TRY p()->setGamma(v); CV4D_CATCH }

    virtual double __cdecl GetCoef0()      { CV4D_TRY return p()->getCoef0(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetCoef0(double v) { CV4D_TRY p()->setCoef0(v); CV4D_CATCH }

    virtual double __cdecl GetDegree()      { CV4D_TRY return p()->getDegree(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetDegree(double v) { CV4D_TRY p()->setDegree(v); CV4D_CATCH }

    virtual double __cdecl GetC()      { CV4D_TRY return p()->getC(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetC(double v) { CV4D_TRY p()->setC(v); CV4D_CATCH }

    virtual double __cdecl GetNu()      { CV4D_TRY return p()->getNu(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetNu(double v) { CV4D_TRY p()->setNu(v); CV4D_CATCH }

    virtual double __cdecl GetP()      { CV4D_TRY return p()->getP(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetP(double v) { CV4D_TRY p()->setP(v); CV4D_CATCH }

    virtual int __cdecl GetKernelType()       { CV4D_TRY return p()->getKernelType(); CV4D_CATCH return 0; }
    virtual void __cdecl SetKernel(int v)     { CV4D_TRY p()->setKernel(v); CV4D_CATCH }

    virtual void __cdecl GetClassWeights(OcvMat* dst)
    { CV4D_TRY if (dst) M(dst) = p()->getClassWeights(); CV4D_CATCH }
    virtual void __cdecl SetClassWeights(OcvMat* val)
    { CV4D_TRY if (val) p()->setClassWeights(M(val)); CV4D_CATCH }

    virtual void __cdecl GetTermCriteria(OcvTermCriteria* dst)
    {
        CV4D_TRY
            if (!dst) return;
            cv::TermCriteria t = p()->getTermCriteria();
            dst->type = t.type; dst->maxCount = t.maxCount; dst->epsilon = t.epsilon;
        CV4D_CATCH
    }
    virtual void __cdecl SetTermCriteria(OcvTermCriteria* v)
    { CV4D_TRY if (v) p()->setTermCriteria(To(*v)); CV4D_CATCH }

    // 自动网格搜索训练（默认网格）
    virtual int __cdecl TrainAuto(OcvMat* samples, int layout, OcvMat* responses, int kFold)
    {
        CV4D_TRY
            if (!p() || !samples || !responses) return 0;
            return p()->trainAuto(M(samples), layout, M(responses), kFold) ? 1 : 0;
        CV4D_CATCH
        return 0;
    }

    virtual void __cdecl GetSupportVectors(OcvMat* dst)
    { CV4D_TRY if (dst) M(dst) = p()->getSupportVectors(); CV4D_CATCH }

    // i: 0..分类数-1（回归时为 0），返回 rho
    virtual double __cdecl GetDecisionFunction(int i, OcvMat* alpha, OcvMat* svidx)
    {
        CV4D_TRY
            return p()->getDecisionFunction(i,
                       alpha ? M(alpha) : cv::noArray(),
                       svidx ? M(svidx) : cv::noArray());
        CV4D_CATCH
        return 0.0;
    }
};

//==============================================================================
//  KNearest
//==============================================================================
class OcvMlKNearest : public OcvMlStatModel
{
public:
    void __cdecl DestroySelf() { delete this; }

    cv::Ptr<cv::ml::KNearest> p() { return m.staticCast<cv::ml::KNearest>(); }

    virtual int  __cdecl GetDefaultK() { CV4D_TRY return p()->getDefaultK(); CV4D_CATCH return 0; }
    virtual void __cdecl SetDefaultK(int v) { CV4D_TRY p()->setDefaultK(v); CV4D_CATCH }

    virtual int  __cdecl GetIsClassifier() { CV4D_TRY return p()->getIsClassifier() ? 1 : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetIsClassifier(int v) { CV4D_TRY p()->setIsClassifier(v != 0); CV4D_CATCH }

    virtual int  __cdecl GetEmax() { CV4D_TRY return p()->getEmax(); CV4D_CATCH return 0; }
    virtual void __cdecl SetEmax(int v) { CV4D_TRY p()->setEmax(v); CV4D_CATCH }

    virtual int  __cdecl GetAlgorithmType() { CV4D_TRY return p()->getAlgorithmType(); CV4D_CATCH return 0; }
    virtual void __cdecl SetAlgorithmType(int v) { CV4D_TRY p()->setAlgorithmType(v); CV4D_CATCH }

    virtual float __cdecl FindNearest(OcvMat* samples, int k, OcvMat* results,
                                      OcvMat* neighborResponses, OcvMat* dist)
    {
        CV4D_TRY
            if (!p() || !samples) return 0.0f;
            return p()->findNearest(M(samples), k,
                                    results ? M(results) : cv::noArray(),
                                    neighborResponses ? M(neighborResponses) : cv::noArray(),
                                    dist ? M(dist) : cv::noArray());
        CV4D_CATCH
        return 0.0f;
    }
};

//==============================================================================
//  NormalBayesClassifier
//==============================================================================
class OcvMlNormalBayes : public OcvMlStatModel
{
public:
    void __cdecl DestroySelf() { delete this; }

    virtual float __cdecl PredictProb(OcvMat* inputs, OcvMat* outputs,
                                      OcvMat* outputProbs, int flags)
    {
        CV4D_TRY
            if (!m || !inputs) return 0.0f;
            return m.staticCast<cv::ml::NormalBayesClassifier>()->predictProb(
                       M(inputs),
                       outputs ? M(outputs) : cv::noArray(),
                       outputProbs ? M(outputProbs) : cv::noArray(),
                       flags);
        CV4D_CATCH
        return 0.0f;
    }
};

//==============================================================================
//  ANN_MLP
//==============================================================================
class OcvMlANNMLP : public OcvMlStatModel
{
public:
    void __cdecl DestroySelf() { delete this; }

    cv::Ptr<cv::ml::ANN_MLP> p() { return m.staticCast<cv::ml::ANN_MLP>(); }

    virtual void __cdecl SetTrainMethod(int method, double param1, double param2)
    { CV4D_TRY p()->setTrainMethod(method, param1, param2); CV4D_CATCH }
    virtual int  __cdecl GetTrainMethod() { CV4D_TRY return p()->getTrainMethod(); CV4D_CATCH return 0; }

    virtual void __cdecl SetActivationFunction(int type, double param1, double param2)
    { CV4D_TRY p()->setActivationFunction(type, param1, param2); CV4D_CATCH }

    /// sizes 是 1xN 的 CV_32S Mat，例如 [2, 64, 16, 1]
    virtual void __cdecl SetLayerSizes(OcvMat* sizes)
    { CV4D_TRY if (sizes) p()->setLayerSizes(M(sizes)); CV4D_CATCH }
    virtual void __cdecl GetLayerSizes(OcvMat* dst)
    { CV4D_TRY if (dst) M(dst) = p()->getLayerSizes(); CV4D_CATCH }

    virtual void __cdecl GetTermCriteria(OcvTermCriteria* dst)
    {
        CV4D_TRY
            if (!dst) return;
            cv::TermCriteria t = p()->getTermCriteria();
            dst->type = t.type; dst->maxCount = t.maxCount; dst->epsilon = t.epsilon;
        CV4D_CATCH
    }
    virtual void __cdecl SetTermCriteria(OcvTermCriteria* v)
    { CV4D_TRY if (v) p()->setTermCriteria(To(*v)); CV4D_CATCH }

    virtual double __cdecl GetBackpropWeightScale() { CV4D_TRY return p()->getBackpropWeightScale(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetBackpropWeightScale(double v) { CV4D_TRY p()->setBackpropWeightScale(v); CV4D_CATCH }
    virtual double __cdecl GetBackpropMomentumScale() { CV4D_TRY return p()->getBackpropMomentumScale(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetBackpropMomentumScale(double v) { CV4D_TRY p()->setBackpropMomentumScale(v); CV4D_CATCH }

    virtual double __cdecl GetRpropDW0() { CV4D_TRY return p()->getRpropDW0(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetRpropDW0(double v) { CV4D_TRY p()->setRpropDW0(v); CV4D_CATCH }
    virtual double __cdecl GetRpropDWPlus() { CV4D_TRY return p()->getRpropDWPlus(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetRpropDWPlus(double v) { CV4D_TRY p()->setRpropDWPlus(v); CV4D_CATCH }
    virtual double __cdecl GetRpropDWMinus() { CV4D_TRY return p()->getRpropDWMinus(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetRpropDWMinus(double v) { CV4D_TRY p()->setRpropDWMinus(v); CV4D_CATCH }
    virtual double __cdecl GetRpropDWMin() { CV4D_TRY return p()->getRpropDWMin(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetRpropDWMin(double v) { CV4D_TRY p()->setRpropDWMin(v); CV4D_CATCH }
    virtual double __cdecl GetRpropDWMax() { CV4D_TRY return p()->getRpropDWMax(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetRpropDWMax(double v) { CV4D_TRY p()->setRpropDWMax(v); CV4D_CATCH }

    /// 把权重矩阵写出 / 写入（调试用，格式与 OpenCV 内部一致）
    virtual void __cdecl GetWeights(int layerIdx, OcvMat* dst)
    { CV4D_TRY if (dst) M(dst) = p()->getWeights(layerIdx); CV4D_CATCH }
};

//==============================================================================
//  DTrees（RTrees / Boost 的基类）
//==============================================================================
class OcvMlDTrees : public OcvMlStatModel
{
public:
    void __cdecl DestroySelf() { delete this; }

    cv::Ptr<cv::ml::DTrees> p() { return m.staticCast<cv::ml::DTrees>(); }

    virtual int  __cdecl GetMaxCategories() { CV4D_TRY return p()->getMaxCategories(); CV4D_CATCH return 0; }
    virtual void __cdecl SetMaxCategories(int v) { CV4D_TRY p()->setMaxCategories(v); CV4D_CATCH }

    virtual int  __cdecl GetMaxDepth() { CV4D_TRY return p()->getMaxDepth(); CV4D_CATCH return 0; }
    virtual void __cdecl SetMaxDepth(int v) { CV4D_TRY p()->setMaxDepth(v); CV4D_CATCH }

    virtual int  __cdecl GetMinSampleCount() { CV4D_TRY return p()->getMinSampleCount(); CV4D_CATCH return 0; }
    virtual void __cdecl SetMinSampleCount(int v) { CV4D_TRY p()->setMinSampleCount(v); CV4D_CATCH }

    virtual int  __cdecl GetCVFolds() { CV4D_TRY return p()->getCVFolds(); CV4D_CATCH return 0; }
    virtual void __cdecl SetCVFolds(int v) { CV4D_TRY p()->setCVFolds(v); CV4D_CATCH }

    virtual int  __cdecl GetUseSurrogates() { CV4D_TRY return p()->getUseSurrogates() ? 1 : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetUseSurrogates(int v) { CV4D_TRY p()->setUseSurrogates(v != 0); CV4D_CATCH }

    virtual int  __cdecl GetUse1SERule() { CV4D_TRY return p()->getUse1SERule() ? 1 : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetUse1SERule(int v) { CV4D_TRY p()->setUse1SERule(v != 0); CV4D_CATCH }

    virtual int  __cdecl GetTruncatePrunedTree() { CV4D_TRY return p()->getTruncatePrunedTree() ? 1 : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetTruncatePrunedTree(int v) { CV4D_TRY p()->setTruncatePrunedTree(v != 0); CV4D_CATCH }

    virtual double __cdecl GetRegressionAccuracy() { CV4D_TRY return p()->getRegressionAccuracy(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetRegressionAccuracy(double v) { CV4D_TRY p()->setRegressionAccuracy(v); CV4D_CATCH }
};

//==============================================================================
//  RTrees
//==============================================================================
class OcvMlRTrees : public OcvMlDTrees
{
public:
    void __cdecl DestroySelf() { delete this; }

    cv::Ptr<cv::ml::RTrees> q() { return m.staticCast<cv::ml::RTrees>(); }

    virtual int  __cdecl GetCalculateVarImportance() { CV4D_TRY return q()->getCalculateVarImportance() ? 1 : 0; CV4D_CATCH return 0; }
    virtual void __cdecl SetCalculateVarImportance(int v) { CV4D_TRY q()->setCalculateVarImportance(v != 0); CV4D_CATCH }

    virtual int  __cdecl GetActiveVarCount() { CV4D_TRY return q()->getActiveVarCount(); CV4D_CATCH return 0; }
    virtual void __cdecl SetActiveVarCount(int v) { CV4D_TRY q()->setActiveVarCount(v); CV4D_CATCH }

    virtual void __cdecl GetRtTermCriteria(OcvTermCriteria* dst)
    {
        CV4D_TRY
            if (!dst) return;
            cv::TermCriteria t = q()->getTermCriteria();
            dst->type = t.type; dst->maxCount = t.maxCount; dst->epsilon = t.epsilon;
        CV4D_CATCH
    }
    virtual void __cdecl SetRtTermCriteria(OcvTermCriteria* v)
    { CV4D_TRY if (v) q()->setTermCriteria(To(*v)); CV4D_CATCH }

    virtual void __cdecl GetVarImportance(OcvMat* dst)
    { CV4D_TRY if (dst) M(dst) = q()->getVarImportance(); CV4D_CATCH }

    /// 投票结果写入 results
    virtual void __cdecl GetVotes(OcvMat* samples, OcvMat* results, int flags)
    {
        CV4D_TRY
            if (!q() || !samples || !results) return;
            q()->getVotes(M(samples), M(results), flags);
        CV4D_CATCH
    }
};

//==============================================================================
//  Boost
//==============================================================================
class OcvMlBoost : public OcvMlDTrees
{
public:
    void __cdecl DestroySelf() { delete this; }

    cv::Ptr<cv::ml::Boost> q() { return m.staticCast<cv::ml::Boost>(); }

    virtual int  __cdecl GetBoostType() { CV4D_TRY return q()->getBoostType(); CV4D_CATCH return 0; }
    virtual void __cdecl SetBoostType(int v) { CV4D_TRY q()->setBoostType(v); CV4D_CATCH }

    virtual int  __cdecl GetWeakCount() { CV4D_TRY return q()->getWeakCount(); CV4D_CATCH return 0; }
    virtual void __cdecl SetWeakCount(int v) { CV4D_TRY q()->setWeakCount(v); CV4D_CATCH }

    virtual double __cdecl GetWeightTrimRate() { CV4D_TRY return q()->getWeightTrimRate(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetWeightTrimRate(double v) { CV4D_TRY q()->setWeightTrimRate(v); CV4D_CATCH }
};

//==============================================================================
//  EM
//==============================================================================
class OcvMlEM : public OcvMlStatModel
{
public:
    void __cdecl DestroySelf() { delete this; }

    cv::Ptr<cv::ml::EM> p() { return m.staticCast<cv::ml::EM>(); }

    virtual int  __cdecl GetClustersNumber() { CV4D_TRY return p()->getClustersNumber(); CV4D_CATCH return 0; }
    virtual void __cdecl SetClustersNumber(int v) { CV4D_TRY p()->setClustersNumber(v); CV4D_CATCH }

    virtual int  __cdecl GetCovarianceMatrixType() { CV4D_TRY return p()->getCovarianceMatrixType(); CV4D_CATCH return 0; }
    virtual void __cdecl SetCovarianceMatrixType(int v) { CV4D_TRY p()->setCovarianceMatrixType(v); CV4D_CATCH }

    virtual void __cdecl GetEmTermCriteria(OcvTermCriteria* dst)
    {
        CV4D_TRY
            if (!dst) return;
            cv::TermCriteria t = p()->getTermCriteria();
            dst->type = t.type; dst->maxCount = t.maxCount; dst->epsilon = t.epsilon;
        CV4D_CATCH
    }
    virtual void __cdecl SetEmTermCriteria(OcvTermCriteria* v)
    { CV4D_TRY if (v) p()->setTermCriteria(To(*v)); CV4D_CATCH }

    virtual void __cdecl GetWeights(OcvMat* dst) { CV4D_TRY if (dst) M(dst) = p()->getWeights(); CV4D_CATCH }
    virtual void __cdecl GetMeans(OcvMat* dst)   { CV4D_TRY if (dst) M(dst) = p()->getMeans();   CV4D_CATCH }

    virtual void __cdecl GetCovs(OcvMatVector* dst)
    {
        CV4D_TRY
            std::vector<cv::Mat> covs;
            p()->getCovs(covs);
            if (!dst) return;
            for (size_t i = 0; i < dst->v.size(); ++i) delete dst->v[i];
            dst->v.clear();
            for (size_t i = 0; i < covs.size(); ++i) dst->v.push_back(new OcvMat(covs[i]));
        CV4D_CATCH
    }

    virtual int __cdecl TrainE(OcvMat* samples, OcvMat* means0, OcvMat* covs0,
                               OcvMat* weights0, OcvMat* logLikelihoods,
                               OcvMat* labels, OcvMat* probs)
    {
        CV4D_TRY
            if (!p() || !samples) return 0;
            return p()->trainE(M(samples),
                               means0 ? M(means0) : cv::noArray(),
                               covs0 ? M(covs0) : cv::noArray(),
                               weights0 ? M(weights0) : cv::noArray(),
                               logLikelihoods ? M(logLikelihoods) : cv::noArray(),
                               labels ? M(labels) : cv::noArray(),
                               probs ? M(probs) : cv::noArray()) ? 1 : 0;
        CV4D_CATCH
        return 0;
    }

    virtual int __cdecl TrainM(OcvMat* samples, OcvMat* probs0, OcvMat* logLikelihoods,
                               OcvMat* labels, OcvMat* probs)
    {
        CV4D_TRY
            if (!p() || !samples) return 0;
            return p()->trainM(M(samples),
                               probs0 ? M(probs0) : cv::noArray(),
                               logLikelihoods ? M(logLikelihoods) : cv::noArray(),
                               labels ? M(labels) : cv::noArray(),
                               probs ? M(probs) : cv::noArray()) ? 1 : 0;
        CV4D_CATCH
        return 0;
    }

    /// 返回 logLikelihood，likelihood 写入 outLikelihood
    virtual double __cdecl Predict2(OcvMat* sample, double* outLikelihood, OcvMat* probs)
    {
        CV4D_TRY
            if (!p() || !sample) return 0.0;
            cv::Vec2d r = p()->predict2(M(sample), probs ? M(probs) : cv::noArray());
            if (outLikelihood) *outLikelihood = r[1];
            return r[0];
        CV4D_CATCH
        return 0.0;
    }
};

//==============================================================================
//  LogisticRegression
//==============================================================================
class OcvMlLogisticRegression : public OcvMlStatModel
{
public:
    void __cdecl DestroySelf() { delete this; }

    cv::Ptr<cv::ml::LogisticRegression> p() { return m.staticCast<cv::ml::LogisticRegression>(); }

    virtual double __cdecl GetLearningRate() { CV4D_TRY return p()->getLearningRate(); CV4D_CATCH return 0; }
    virtual void   __cdecl SetLearningRate(double v) { CV4D_TRY p()->setLearningRate(v); CV4D_CATCH }

    virtual int  __cdecl GetIterations() { CV4D_TRY return p()->getIterations(); CV4D_CATCH return 0; }
    virtual void __cdecl SetIterations(int v) { CV4D_TRY p()->setIterations(v); CV4D_CATCH }

    virtual int  __cdecl GetRegularization() { CV4D_TRY return p()->getRegularization(); CV4D_CATCH return 0; }
    virtual void __cdecl SetRegularization(int v) { CV4D_TRY p()->setRegularization(v); CV4D_CATCH }

    virtual int  __cdecl GetLrTrainMethod() { CV4D_TRY return p()->getTrainMethod(); CV4D_CATCH return 0; }
    virtual void __cdecl SetLrTrainMethod(int v) { CV4D_TRY p()->setTrainMethod(v); CV4D_CATCH }

    virtual int  __cdecl GetMiniBatchSize() { CV4D_TRY return p()->getMiniBatchSize(); CV4D_CATCH return 0; }
    virtual void __cdecl SetMiniBatchSize(int v) { CV4D_TRY p()->setMiniBatchSize(v); CV4D_CATCH }

    virtual void __cdecl GetLrTermCriteria(OcvTermCriteria* dst)
    {
        CV4D_TRY
            if (!dst) return;
            cv::TermCriteria t = p()->getTermCriteria();
            dst->type = t.type; dst->maxCount = t.maxCount; dst->epsilon = t.epsilon;
        CV4D_CATCH
    }
    virtual void __cdecl SetLrTermCriteria(OcvTermCriteria* v)
    { CV4D_TRY if (v) p()->setTermCriteria(To(*v)); CV4D_CATCH }
};

//==============================================================================
//  工厂
//==============================================================================
CV4D_API OcvMlTrainData* __cdecl Ml_TrainDataCreate(OcvMat* samples, int layout,
                                                    OcvMat* responses)
{
    CV4D_TRY
        if (!samples || !responses) return nullptr;
        OcvMlTrainData* d = new OcvMlTrainData();
        d->td = cv::ml::TrainData::create(M(samples), layout, M(responses));
        return d;
    CV4D_CATCH
    return nullptr;
}

CV4D_API void __cdecl DestroyOcvMlTrainData(OcvMlTrainData* p) { if (p) p->DestroySelf(); }

#define CV4D_ML_FACTORY(Name, Cls, CreateExpr)                              \
    CV4D_API Cls* __cdecl Ml_Create##Name()                                 \
    {                                                                       \
        CV4D_TRY                                                            \
            Cls* o = new Cls();                                             \
            o->m = CreateExpr;                                              \
            return o;                                                       \
        CV4D_CATCH                                                          \
        return nullptr;                                                     \
    }

CV4D_ML_FACTORY(SVM,                  OcvMlSVM,                  cv::ml::SVM::create())
CV4D_ML_FACTORY(KNearest,             OcvMlKNearest,             cv::ml::KNearest::create())
CV4D_ML_FACTORY(NormalBayes,          OcvMlNormalBayes,          cv::ml::NormalBayesClassifier::create())
CV4D_ML_FACTORY(ANNMLP,               OcvMlANNMLP,               cv::ml::ANN_MLP::create())
CV4D_ML_FACTORY(DTrees,               OcvMlDTrees,               cv::ml::DTrees::create())
CV4D_ML_FACTORY(RTrees,               OcvMlRTrees,               cv::ml::RTrees::create())
CV4D_ML_FACTORY(Boost,                OcvMlBoost,                cv::ml::Boost::create())
CV4D_ML_FACTORY(EM,                   OcvMlEM,                   cv::ml::EM::create())
CV4D_ML_FACTORY(LogisticRegression,   OcvMlLogisticRegression,   cv::ml::LogisticRegression::create())

#undef CV4D_ML_FACTORY

#define CV4D_ML_LOADER(Name, Cls, LoadExpr)                                 \
    CV4D_API Cls* __cdecl Ml_Load##Name(const char* path)                   \
    {                                                                       \
        CV4D_TRY                                                            \
            Cls* o = new Cls();                                             \
            o->m = LoadExpr;                                                \
            return o;                                                       \
        CV4D_CATCH                                                          \
        return nullptr;                                                     \
    }

CV4D_ML_LOADER(SVM,                OcvMlSVM,                cv::ml::SVM::load(path ? path : "").staticCast<cv::ml::StatModel>())
CV4D_ML_LOADER(KNearest,           OcvMlKNearest,           cv::ml::KNearest::load(path ? path : "").staticCast<cv::ml::StatModel>())
CV4D_ML_LOADER(NormalBayes,        OcvMlNormalBayes,        cv::ml::NormalBayesClassifier::load(path ? path : "").staticCast<cv::ml::StatModel>())
CV4D_ML_LOADER(ANNMLP,             OcvMlANNMLP,             cv::ml::ANN_MLP::load(path ? path : "").staticCast<cv::ml::StatModel>())
CV4D_ML_LOADER(DTrees,             OcvMlDTrees,             cv::ml::DTrees::load(path ? path : "").staticCast<cv::ml::StatModel>())
CV4D_ML_LOADER(RTrees,             OcvMlRTrees,             cv::ml::RTrees::load(path ? path : "").staticCast<cv::ml::StatModel>())
CV4D_ML_LOADER(Boost,              OcvMlBoost,              cv::ml::Boost::load(path ? path : "").staticCast<cv::ml::StatModel>())
CV4D_ML_LOADER(EM,                 OcvMlEM,                 cv::ml::EM::load(path ? path : "").staticCast<cv::ml::StatModel>())
CV4D_ML_LOADER(LogisticRegression, OcvMlLogisticRegression, cv::ml::LogisticRegression::load(path ? path : "").staticCast<cv::ml::StatModel>())

#undef CV4D_ML_LOADER

#define CV4D_ML_DESTROY(Name, Cls)                                          \
    CV4D_API void __cdecl DestroyOcvMl##Name(Cls* p) { if (p) p->DestroySelf(); }

CV4D_ML_DESTROY(SVM,                OcvMlSVM)
CV4D_ML_DESTROY(KNearest,           OcvMlKNearest)
CV4D_ML_DESTROY(NormalBayes,        OcvMlNormalBayes)
CV4D_ML_DESTROY(ANNMLP,             OcvMlANNMLP)
CV4D_ML_DESTROY(DTrees,             OcvMlDTrees)
CV4D_ML_DESTROY(RTrees,             OcvMlRTrees)
CV4D_ML_DESTROY(Boost,              OcvMlBoost)
CV4D_ML_DESTROY(EM,                 OcvMlEM)
CV4D_ML_DESTROY(LogisticRegression, OcvMlLogisticRegression)

#undef CV4D_ML_DESTROY

CV4D_API void __cdecl DestroyOcvMlStatModel(OcvMlStatModel* p) { if (p) p->DestroySelf(); }
