// A static sloping floor viewed from a body that can move vertically.
#include "GroundHeight.h"
#include <rtabmap/core/LaserScan.h>
#include <iostream>
#include <stdexcept>

int main()
{
    using namespace rtabmap;
    ParametersMap params{{"Grid/Sensor","0"},{"Grid/RangeMax","8"},
                         {"Grid/3D","true"},{"Grid/CellSize","0.04"},
                         {"Grid/NormalsSegmentation","false"},{"Grid/MaxGroundHeight","0.35"}};
    motus::GroundHeight tracker(params);
    auto observe=[&](double stamp, float x, float odomZ, float trueZ)
    {
        cv::Mat samples(1,80*80,CV_32FC3);
        for(int i=0;i<80;++i)
            for(int j=0;j<80;++j)
            {
                const float ahead=.8f+.032f*i, left=-1.28f+.032f*j;
                samples.at<cv::Vec3f>(0,80*i+j)={ahead,left,.03f*(ahead+x)-trueZ};
            }
        SensorData data;
        data.setStamp(stamp);
        data.setLaserScan(LaserScan(samples,0,0,LaserScan::kXYZ));
        Transform pose(x,0.f,odomZ,0.f,0.f,0.f);
        tracker.observe(data,pose);
        if(pose.z()!=odomZ) throw std::runtime_error("mutated source pose");
        return tracker.offset();
    };
    if(observe(1.,0.f,0.f,0.f)!=0.) return 1;
    if(std::abs(observe(1.4,.12f,.08f,.08f))>.01)
        throw std::runtime_error("real 8 cm lift over a sloping floor was suppressed");
    const double drift=observe(1.8,.18f,.04f,0.f);
    if(drift>-.01 || drift<-.05) throw std::runtime_error("overlapping surfaces did not correct odometry drift");
    if(observe(2.,8.f,.10f,0.f)!=drift)
        throw std::runtime_error("disjoint surfaces changed previous height correction");
    if(observe(5.,0.f,.13f,0.f)!=drift)
        throw std::runtime_error("expired surfaces affected a later revisit");
    tracker.clearObservations();
    if(observe(5.3,0.f,.04f,0.f)!=drift)
        throw std::runtime_error("a gap reused old surfaces or lost the confirmed gauge offset");

    // Verify yaw-only gravity-aligned propagation eliminates tilted-anchor Venetian-blind shear.
    const Transform tiltedAnchor(1.0f, 2.0f, 0.25f, 0.025f, 0.035f, 0.5f);
    const Transform odom0(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.1f);
    const Transform odom1(1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.1f);
    const Transform odom2(2.0f, 0.0f, 0.08f, 0.0f, -0.08f, 0.1f); // 8 cm climb on a ramp
    const Transform prop1=motus::ground_height::propagateGravityAlignedPose(tiltedAnchor,odom0,odom1);
    if(std::abs(prop1.z()-tiltedAnchor.z())>1e-5f)
        throw std::runtime_error("horizontal step leaked into map z");
    if(std::abs(prop1.r31()-odom1.r31())>1e-5f ||
       std::abs(prop1.r32()-odom1.r32())>1e-5f ||
       std::abs(prop1.r33()-odom1.r33())>1e-5f)
        throw std::runtime_error("propagated pose retained spurious anchor tilt");
    const Transform prop2=motus::ground_height::propagateGravityAlignedPose(prop1,odom1,odom2);
    const Transform expectedRel=odom1.inverse()*odom2;
    const Transform actualRel=prop1.inverse()*prop2;
    if(std::abs(prop2.z()-(prop1.z()+0.08f))>1e-5f ||
       (expectedRel.inverse()*actualRel).getNorm()>1e-5f)
        throw std::runtime_error("consecutive gravity-aligned steps were not a rigid isometry");

    std::cout<<"PASS observed height drift correction "<<drift<<" m"<<std::endl;
}
