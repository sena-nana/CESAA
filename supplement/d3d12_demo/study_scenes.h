// MIT. Holdout inputs for the selector study. Included in cesaa_ext.
inline SceneData BuildHoldout(int kind, int pose) {
  SceneData s;
  s.name = kind == 0 ? "H1 lace" : kind == 1 ? "H2 mosaic" : "H3 fabric";
  const int n = 512;
  std::vector<uint8_t> pixels(n * n * 4);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      float x = (i + .5f) / n, y = (j + .5f) / n;
      float a = 1, r, g, b;
      if (kind == 0) {
        float u = x * 170 + 8 * std::sin(y * 17),
              v = y * 110 + 6 * std::cos(x * 13);
        a = Clamp01(1.4f - 3 * std::min(std::fabs(std::sin(u)),
                                        std::fabs(std::sin(v))));
        r = .01f;
        g = .035f;
        b = .09f;
      } else if (kind == 1) {
        int id = ((i / 7) * 31 + (j / 11) * 17 + (i / 7) * (j / 11)) % 29;
        r = id / 30.f;
        g = (id % 5) / 5.f;
        b = (id % 3) / 3.f;
        a = (i % 7 == 0 || j % 11 == 0) ? .32f : 1.f;
      } else {
        float wave = std::sin(140 * x + 13 * std::sin(12 * y));
        a = Clamp01(40 * (.44f - std::hypot(x - .5f, y - .5f)) + 2 * wave);
        r = .63f + .32f * wave;
        g = .14f + .12f * std::cos(y * 130);
        b = .15f + .7f * x;
      }
      float c[4] = {r * a, g * a, b * a, a};
      EncodeUnpremulSrgb1Ulp(c, pixels.data() + (j * n + i) * 4);
    }
  s.tex = BuildMitchellChainFromLevel0(n, std::move(pixels));
  for (int layer = 0; layer < (kind == 2 ? 6 : 1); ++layer) {
    DrawCallDesc dc;
    float t = .13f * pose + layer * .72f;
    AppendQuadGrid(
        s.verts, s.inds, 36, 30, -.58f, -.76f, .58f, .76f, 0, 0, 1, 1,
        [&](float x, float y, float &ox, float &oy) {
          ox = (.95f - .07f * layer) * x + .095f * std::sin(y * 4 + t) +
               .035f * std::cos(x * 7 - y * 3 + t);
          oy = (.84f - .05f * layer) * y + .067f * std::cos(x * 6 - t) +
               .05f * std::sin(y * 4 + t * 2);
          if (kind == 1)
            ox *= (.56f + .37f * y);
        },
        dc.startIndex, dc.indexCount);
    if (kind == 2 && layer == 0) {
      dc.clipGroup = 0;
      s.maskDraws.push_back(dc);
    } else {
      if (layer > 1)
        dc.clipGroup = 0;
      if (layer == 3)
        dc.blend = ExtBlend::Multiply;
      if (layer >= 4)
        dc.blend = ExtBlend::Additive;
      s.colorDraws.push_back(dc);
    }
  }
  return s;
}

// Final holdout. A braided translucent graphic with fine diagonal hatching
// deforms over a background with a separate moving clip and additive rim.
inline SceneData BuildBraids(int pose) {
    SceneData s;
    s.name = "Braid holdout";
    constexpr int n = 1024;
    std::vector<uint8_t> pixels(n*n*4);
    for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i) {
        float x = (i+.5f)/n-.5f, y = (j+.5f)/n-.5f;
        float r = std::hypot(x,y);
        float angle = std::atan2(y,x);
        float strands = std::sin(73*r + 2*std::sin(9*angle + r*12));
        float hatch = Clamp01(2*std::sin(310*(x+y)+std::cos(34*y)));
        float a = Clamp01((.47f-r)*110)*Clamp01(3*(strands+.27f));
        float c[] = {a*(.3f+.67f*hatch), a*(.53f+.4f*std::sin(7*angle)),
                     a*(.85f-.6f*hatch),a};
        EncodeUnpremulSrgb1Ulp(c, pixels.data()+(j*n+i)*4);
    }
    s.tex = BuildMitchellChainFromLevel0(n,std::move(pixels));
    for(int k=0;k<5;++k) {
        DrawCallDesc dc;
        float t = pose*.17f+k*.91f;
        AppendQuadGrid(s.verts,s.inds,48,40,-.6f,-.79f,.6f,.79f,0,0,1,1,
            [&](float x,float y,float& u,float& v) {
                u = x*(.75f+.15f*std::cos(t)) + .13f*std::sin(3*y+t)+.07f*k-.16f;
                v = y*(.74f+.13f*std::sin(t)) + .08f*std::cos(5*x-2*t)+.06f*std::sin(4*y+t);
            },dc.startIndex,dc.indexCount);
        if(k==0){dc.clipGroup=0;s.maskDraws.push_back(dc);}
        else {
            if(k==2||k==3)dc.clipGroup=0;
            if(k==3)dc.blend=ExtBlend::Multiply;
            if(k==4)dc.blend=ExtBlend::Additive;
            s.colorDraws.push_back(dc);
        }
    }
    return s;
}
