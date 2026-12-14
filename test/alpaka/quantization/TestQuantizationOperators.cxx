// Quantized unary/activation, normalization (BatchNorm, GroupNorm), pooling (MaxPool,
// GlobalAveragePool), and reduction (ReduceMean, ReduceL2) fixtures on Alpaka CUDA.
// Mirrors the emit_qdq_* / emit_fp16_* functions in QuantizedModelGenerator.py.

#include "QuantizationTestFixture.hxx"

#include "FP16_ReduceL2_FromONNX_GPU_ALPAKA.hxx"
#include "FP16_UnarySigmoid_FromONNX_GPU_ALPAKA.hxx"
#include "QDQ_BatchNorm_FromONNX_GPU_ALPAKA.hxx"
#include "QDQ_GlobalAvgPool_FromONNX_GPU_ALPAKA.hxx"
#include "QDQ_GroupNorm_FromONNX_GPU_ALPAKA.hxx"
#include "QDQ_MaxPool_FromONNX_GPU_ALPAKA.hxx"
#include "QDQ_ReduceMean_FromONNX_GPU_ALPAKA.hxx"
#include "QDQ_UnaryLeakyRelu_FromONNX_GPU_ALPAKA.hxx"

TEST_F(QuantizationAlpakaTest, UnaryLeakyReluMatchesExactReference)
{
   constexpr double scale = 0.25;
   constexpr double alpha = 0.25;
   std::vector<float> x(8 * 16), expected(x.size());
   for (Idx i = 0; i < x.size(); ++i) {
      x[i] = static_cast<float>(static_cast<int>((i * 5 + 1) % 9) - 4);
      const double q = EncodeInt8(x[i], scale) * scale;
      expected[i] = FakeQuantInt8(q >= 0.0 ? q : alpha * q, scale);
   }
   auto x_d = ToDevice(x);
   SOFIE_QDQ_UnaryLeakyRelu::Session<Gpu> model("QDQ_UnaryLeakyRelu_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), x_d), expected, "int8 LeakyRelu");
}

TEST_F(QuantizationAlpakaTest, FP16UnarySigmoidMatchesReference)
{
   std::vector<float> x(8 * 16), expected(x.size());
   for (Idx i = 0; i < x.size(); ++i) {
      x[i] = (static_cast<float>((i * 5 + 1) % 13) - 6.0f) * 0.5f;
      const double v = RoundToFp16(x[i]);
      expected[i] = static_cast<float>(RoundToFp16(1.0 / (1.0 + std::exp(-v))));
   }
   auto x_d = ToDevice(x);
   SOFIE_FP16_UnarySigmoid::Session<Gpu> model("FP16_UnarySigmoid_FromONNX_GPU_ALPAKA.dat");
   ExpectWithinFp16Ulps(Infer<float>(model, expected.size(), x_d), expected, 1.0, "fp16 Sigmoid");
}

TEST_F(QuantizationAlpakaTest, QDQBatchNormMatchesExactReference)
{
   constexpr double scale = 0.25;
   constexpr double bnScale[4] = {2.0, 2.0, 2.0, 2.0};
   constexpr double bnBias[4] = {-0.5, 0.0, 0.5, 1.0};
   constexpr double bnMean[4] = {0.0, 0.5, -0.5, 1.0};
   constexpr double bnVar[4] = {3.75, 3.75, 3.75, 3.75};
   constexpr double eps = 0.25;

   std::vector<float> x(2 * 4 * 2 * 2), expected(x.size());
   for (Idx i = 0; i < x.size(); ++i) {
      x[i] = (static_cast<float>((i * 5 + 1) % 9) - 4.0f) * 2.0f;
      const Idx c = (i / 4) % 4;
      const double q = EncodeInt8(x[i], scale) * scale;
      const double y = (q - bnMean[c]) / std::sqrt(bnVar[c] + eps) * bnScale[c] + bnBias[c];
      expected[i] = FakeQuantInt8(y, scale);
   }
   auto x_d = ToDevice(x);
   SOFIE_QDQ_BatchNorm::Session<Gpu> model("QDQ_BatchNorm_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), x_d), expected, "int8 BatchNorm");
}

TEST_F(QuantizationAlpakaTest, QDQGroupNormMatchesExactReference)
{
   constexpr double scale = 0.25;
   constexpr double gnScale[4] = {1.0, 2.0, 1.0, 2.0};
   constexpr double gnBias[4] = {0.0, 0.5, -0.5, 0.5};
   constexpr double eps = 1e-5;

   // Group 0 (c=0,1) and Group 1 (c=2,3) each have four -2s and four +2s: mean=0, var=4.
   std::vector<float> x(2 * 4 * 2 * 2), expected(x.size());
   for (Idx n = 0; n < 2; ++n) {
      for (Idx c = 0; c < 4; ++c) {
         for (Idx s = 0; s < 4; ++s) {
            const Idx idx = n * 16 + c * 4 + s;
            float val = 0.0f;
            if (c == 0)
               val = -2.0f;
            else if (c == 1)
               val = 2.0f;
            else if (c == 2)
               val = (s % 2 == 0) ? 2.0f : -2.0f;
            else
               val = (s % 2 == 0) ? -2.0f : 2.0f;
            x[idx] = val;
            const double y = (val / std::sqrt(4.0 + eps)) * gnScale[c] + gnBias[c];
            expected[idx] = FakeQuantInt8(y, scale);
         }
      }
   }
   auto x_d = ToDevice(x);
   SOFIE_QDQ_GroupNorm::Session<Gpu> model("QDQ_GroupNorm_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), x_d), expected, "int8 GroupNorm");
}

TEST_F(QuantizationAlpakaTest, QDQMaxPoolMatchesExactReference)
{
   constexpr double scale = 0.25;
   std::vector<float> x(2 * 4 * 4 * 4);
   for (Idx i = 0; i < x.size(); ++i)
      x[i] = (static_cast<float>((i * 7 + 3) % 17) - 8.0f) * 0.25f;
   // Force an all-negative 2x2 window so MaxPool's -INFINITY initialization is exercised.
   x[0] = -2.0f;
   x[1] = -1.5f;
   x[4] = -1.0f;
   x[5] = -0.5f;

   std::vector<float> expected(2 * 4 * 2 * 2);
   for (Idx nc = 0; nc < 8; ++nc) {
      for (Idx oh = 0; oh < 2; ++oh) {
         for (Idx ow = 0; ow < 2; ++ow) {
            double m = -1e30;
            for (Idx kh = 0; kh < 2; ++kh)
               for (Idx kw = 0; kw < 2; ++kw)
                  m = std::max(m, EncodeInt8(x[nc * 16 + (oh * 2 + kh) * 4 + (ow * 2 + kw)], scale) * scale);
            expected[nc * 4 + oh * 2 + ow] = FakeQuantInt8(m, scale);
         }
      }
   }
   auto x_d = ToDevice(x);
   SOFIE_QDQ_MaxPool::Session<Gpu> model("QDQ_MaxPool_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), x_d), expected, "int8 MaxPool");
}

TEST_F(QuantizationAlpakaTest, QDQGlobalAvgPoolMatchesExactReference)
{
   constexpr double scale = 0.25;
   std::vector<float> x(2 * 4 * 2 * 2);
   for (Idx i = 0; i < x.size(); ++i)
      x[i] = static_cast<float>(static_cast<int>((i * 5 + 1) % 9) - 4);

   std::vector<float> expected(2 * 4);
   for (Idx nc = 0; nc < 8; ++nc) {
      double sum = 0.0;
      for (Idx s = 0; s < 4; ++s)
         sum += EncodeInt8(x[nc * 4 + s], scale) * scale;
      expected[nc] = FakeQuantInt8(sum / 4.0, scale);
   }
   auto x_d = ToDevice(x);
   SOFIE_QDQ_GlobalAvgPool::Session<Gpu> model("QDQ_GlobalAvgPool_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), x_d), expected, "int8 GlobalAveragePool");
}

TEST_F(QuantizationAlpakaTest, QDQReduceMeanMatchesExactReference)
{
   constexpr double scale = 0.125;
   std::vector<float> x(4 * 8);
   for (Idx i = 0; i < x.size(); ++i)
      x[i] = static_cast<float>(static_cast<int>((i * 5 + 1) % 9) - 4);

   std::vector<float> expected(4);
   for (Idx r = 0; r < 4; ++r) {
      double sum = 0.0;
      for (Idx c = 0; c < 8; ++c)
         sum += EncodeInt8(x[r * 8 + c], scale) * scale;
      expected[r] = FakeQuantInt8(sum / 8.0, scale);
   }
   auto x_d = ToDevice(x);
   SOFIE_QDQ_ReduceMean::Session<Gpu> model("QDQ_ReduceMean_FromONNX_GPU_ALPAKA.dat");
   ExpectExact(Infer<float>(model, expected.size(), x_d), expected, "int8 ReduceMean");
}

TEST_F(QuantizationAlpakaTest, FP16ReduceL2MatchesReference)
{
   std::vector<float> x(4 * 8);
   for (Idx i = 0; i < x.size(); ++i)
      x[i] = (static_cast<float>((i * 5 + 1) % 9) - 4.0f) * 0.5f;

   std::vector<float> expected(4);
   for (Idx r = 0; r < 4; ++r) {
      double sumSq = 0.0;
      for (Idx c = 0; c < 8; ++c) {
         const double v = RoundToFp16(x[r * 8 + c]);
         sumSq += v * v;
      }
      expected[r] = static_cast<float>(RoundToFp16(std::sqrt(sumSq)));
   }
   auto x_d = ToDevice(x);
   SOFIE_FP16_ReduceL2::Session<Gpu> model("FP16_ReduceL2_FromONNX_GPU_ALPAKA.dat");
   ExpectWithinFp16Ulps(Infer<float>(model, expected.size(), x_d), expected, 1.0, "fp16 ReduceL2");
}
