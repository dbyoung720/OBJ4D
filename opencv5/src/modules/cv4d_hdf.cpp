//==============================================================================
//  cv4d - OpenCV 5 for Delphi
//  文件: cv4d_hdf.cpp   (模块: hdf HDF5 文件读写)
//------------------------------------------------------------------------------
//  说明: 把 Mat / 标量 / 字符串 存进 .h5 文件，或从 .h5 读回来。
//        这是各语言之间交换大数据（点云、标定表、特征库）最省事的格式。
//        HDF5 文件按"分组(group) -> 数据集(dataset) / 属性(attribute)"组织。
//  典型用法:
//    h := CreateOcvHdf5('data.h5', 0);      // 0 = 读 1 = 写 2 = 读写
//    h.DsCreate(100, 3, CV_32FC1, 'pts', 0);
//    h.DsWrite(pts, 'pts');
//    h.Close;
//  注意: 读写数据集前必须先 DsCreate（写）或文件里已存在（读）。
//==============================================================================
#include "../common/ocv_common.h"
#include <opencv2/hdf.hpp>

using namespace cv4d;

class OcvHdf5
{
public:
    cv::Ptr<cv::hdf::HDF5> impl;

    explicit OcvHdf5(const cv::Ptr<cv::hdf::HDF5>& p) : impl(p) {}

    void __cdecl DestroySelf() { delete this; }

    /// 关闭文件；之后对象不可再用
    virtual void __cdecl Close() { CV4D_TRY if (impl) impl->close(); CV4D_CATCH }

    /// 建分组，例如 'calib/cam0'
    virtual void __cdecl GrCreate(const char* label)
    { CV4D_TRY if (impl) impl->grcreate(label ? label : ""); CV4D_CATCH }

    /// 标签是否存在（分组/数据集都算）
    virtual int __cdecl HlExists(const char* label)
    { CV4D_TRY return (impl && impl->hlexists(label ? label : "")) ? 1 : 0; CV4D_CATCH return 0; }

    virtual int __cdecl AtExists(const char* atLabel)
    { CV4D_TRY return (impl && impl->atexists(atLabel ? atLabel : "")) ? 1 : 0; CV4D_CATCH return 0; }
    virtual void __cdecl AtDelete(const char* atLabel)
    { CV4D_TRY if (impl) impl->atdelete(atLabel ? atLabel : ""); CV4D_CATCH }

    // ---- 属性（标量）----
    virtual void __cdecl AtWriteInt(int value, const char* atLabel)
    { CV4D_TRY if (impl) impl->atwrite(value, atLabel ? atLabel : ""); CV4D_CATCH }
    virtual int __cdecl AtReadInt(const char* atLabel)
    {
        int v = 0;
        CV4D_TRY if (impl) impl->atread(&v, atLabel ? atLabel : ""); CV4D_CATCH
        return v;
    }

    virtual void __cdecl AtWriteDouble(double value, const char* atLabel)
    { CV4D_TRY if (impl) impl->atwrite(value, atLabel ? atLabel : ""); CV4D_CATCH }
    virtual double __cdecl AtReadDouble(const char* atLabel)
    {
        double v = 0;
        CV4D_TRY if (impl) impl->atread(&v, atLabel ? atLabel : ""); CV4D_CATCH
        return v;
    }

    virtual void __cdecl AtWriteString(const char* value, const char* atLabel)
    { CV4D_TRY if (impl) impl->atwrite(std::string(value ? value : ""), atLabel ? atLabel : ""); CV4D_CATCH }
    virtual const char* __cdecl AtReadString(const char* atLabel)
    {
        std::string v;
        CV4D_TRY if (impl) impl->atread(&v, atLabel ? atLabel : ""); CV4D_CATCH
        return TmpStr(v);
    }

    /// 属性里存一个 Mat
    virtual void __cdecl AtWriteMat(OcvMat* value, const char* atLabel)
    { CV4D_TRY if (impl && value) impl->atwrite(M(value), atLabel ? atLabel : ""); CV4D_CATCH }
    virtual void __cdecl AtReadMat(OcvMat* dst, const char* atLabel)
    { CV4D_TRY if (impl && dst) impl->atread(M(dst), atLabel ? atLabel : ""); CV4D_CATCH }

    // ---- 数据集 ----
    /// 建二维数据集；compressLevel 0 表示不压缩（1..9 越大越慢越小）
    virtual void __cdecl DsCreate(int rows, int cols, int type, const char* label, int compressLevel)
    { CV4D_TRY if (impl) impl->dscreate(rows, cols, type, label ? label : "", compressLevel); CV4D_CATCH }

    /// 建 N 维数据集；sizes 传 1xN CV_32S
    virtual void __cdecl DsCreateND(OcvMat* sizes, int type, const char* label)
    {
        if (!sizes) return;
        CV4D_TRY
            std::vector<int> dims;
            cv::Mat s;
            M(sizes).convertTo(s, CV_32S);
            s = s.reshape(1, 1);
            for (int i = 0; i < s.cols; ++i) dims.push_back(s.at<int>(0, i));
            if (impl) impl->dscreate(dims, type, label ? label : "");
        CV4D_CATCH
    }

    virtual void __cdecl DsWrite(OcvMat* value, const char* label)
    { CV4D_TRY if (impl && value) impl->dswrite(M(value), label ? label : ""); CV4D_CATCH }

    virtual void __cdecl DsRead(OcvMat* dst, const char* label)
    { CV4D_TRY if (impl && dst) impl->dsread(M(dst), label ? label : ""); CV4D_CATCH }

    /// 数据集维度，结果放进 1xN CV_32S
    virtual void __cdecl DsGetSize(OcvMat* dst, const char* label)
    {
        if (!dst) return;
        CV4D_TRY
            std::vector<int> d;
            if (impl) d = impl->dsgetsize(label ? label : "");
            cv::Mat m(1, (int)d.size(), CV_32S);
            for (size_t i = 0; i < d.size(); ++i) m.at<int>(0, (int)i) = d[i];
            M(dst) = m;
        CV4D_CATCH
    }

    /// 返回 CV_8UC1 / CV_32FC1 之类的类型编号
    virtual int __cdecl DsGetType(const char* label)
    { CV4D_TRY return impl ? impl->dsgettype(label ? label : "") : 0; CV4D_CATCH return 0; }

    /// 关键点数据集的元素个数（存过 KeyPoint 才有意义）
    virtual int __cdecl KpGetSize(const char* label)
    { CV4D_TRY return impl ? impl->kpgetsize(label ? label : "") : 0; CV4D_CATCH return 0; }
};

CV4D_API void __cdecl DestroyOcvHdf5(OcvHdf5* p) { if (p) p->DestroySelf(); }

/// OpenCV 的 hdf::open 只有一个文件名参数：文件不存在时新建，存在则读写打开。
/// mode 参数保留但当前未使用（为将来 HDF5 flags 预留）
CV4D_API OcvHdf5* __cdecl CreateOcvHdf5(const char* filename, int mode)
{
    CV4D_TRY
        (void)mode;
        cv::Ptr<cv::hdf::HDF5> h = cv::hdf::open(filename ? filename : "");
        if (h.empty()) return nullptr;
        return new OcvHdf5(h);
    CV4D_CATCH
    return nullptr;
}
