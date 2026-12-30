float Gain(float oldHit, float4 c, float4 edge, float4 curve) {
    float rgbEdge=max(edge.r,max(edge.g,edge.b));
    float rgbCurve=max(curve.r,max(curve.g,curve.b));
    float peak=max(c.r,max(c.g,c.b));
    return     (edge.a < 0.939453125f ?
        (rgbEdge < 0.541015625f ?
            (curve.a < 0.982421875f ?
                (rgbCurve < 0.353515625f ?
                    4.031065328e-05f :
                    7.990841987e-04f) :
                (c.a < 0.615234375f ?
                    3.896305105e-03f :
                    8.901642635e-03f)) :
            (c.g < 0.123046875f ?
                (c.a < 0.896484375f ?
                    2.554877428e-03f :
                    2.204012871e-02f) :
                (c.r < 0.658203125f ?
                    2.639903920e-03f :
                    7.556803175e-04f))) :
        (c.r < 0.072265625f ?
            (rgbCurve < 0.689453125f ?
                (rgbCurve < 0.474609375f ?
                    1.127592474e-02f :
                    2.371580526e-02f) :
                (rgbCurve < 1.306640625f ?
                    5.612516031e-02f :
                    1.423710734e-01f)) :
            (c.r < 0.283203125f ?
                (c.g < 0.271484375f ?
                    7.884075865e-03f :
                    3.290827572e-02f) :
                (rgbCurve < 0.992187500f ?
                    2.715373877e-03f :
                    1.130879670e-02f))));
}
