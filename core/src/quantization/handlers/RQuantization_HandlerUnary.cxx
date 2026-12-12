#include "SOFIE/quantization/handlers/RQuantization_Handlers.hxx"

#include "SOFIE/ROperator_Elu.hxx"
#include "SOFIE/ROperator_LeakyRelu.hxx"
#include "SOFIE/ROperator_Selu.hxx"
#include "SOFIE/quantization/handlers/RQuantization_HandlerSupport.hxx"
#include "SOFIE/quantization/lowered/ROperator_QuantizedUnary.hxx"

namespace SOFIE {

namespace {

// Static-shaped, non-folded unary ops with non-empty output lower to ROperator_QuantizedUnary;
// dynamic/shape tensors or folded constants stay on the float path.
bool CanLowerUnary(const QuantContext &ctx)
{
   if (ctx.op.InputCount() != 1 || ctx.op.OutputCount() != 1 || ctx.op.op.IsOutputConstant())
      return false;
   const auto &model = ctx.Graph().Model();
   for (const std::string &t : {ctx.op.Input(0), ctx.op.Output(0)})
      if (model.IsDynamicTensor(t) || model.IsDimInputTensor(t) || model.IsShapeTensor(t))
         return false;
   return ConvertShapeToLength(ctx.Graph().Shape(ctx.op.Output(0))) > 0;
}

} // namespace

QuantForms UnaryHandler::AcceptedInputForms(const QuantContext &ctx, std::size_t input) const
{
   if (input != 0 || !CanLowerUnary(ctx))
      return {EQuantForm::Float};
   const auto &state = ctx.op.InputState(0);
   if (!state.HasGrid() || !IsKernelGrid(*state.spec))
      return {EQuantForm::Float};
   return {EQuantForm::Codes, EQuantForm::Float};
}

QuantForms UnaryHandler::OfferedOutputForms(const QuantContext &ctx, std::size_t output, const QuantSpec &target) const
{
   if (output != 0 || !CanLowerUnary(ctx) || !IsKernelGrid(target))
      return {EQuantForm::Float};
   return {EQuantForm::Codes, EQuantForm::Snapped, EQuantForm::Float};
}

bool UnaryHandler::Lower(const QuantContext &ctx, const LoweringDecision &decision, QuantRewriter &rewriter) const
{
   if (!CanLowerUnary(ctx) || decision.inputs.size() != 1 || decision.outputs.size() != 1)
      return false;
   double alpha = 0.0;
   double gamma = 1.0;
   if (fOp == EOp::LeakyRelu) {
      const auto *lr = dynamic_cast<const ROperator_LeakyRelu<float> *>(&ctx.op.op);
      if (lr == nullptr)
         return Decline(ctx, "expected ROperator_LeakyRelu<float>");
      alpha = static_cast<double>(lr->GetAlpha());
   } else if (fOp == EOp::Elu) {
      const auto *elu = dynamic_cast<const ROperator_Elu<float> *>(&ctx.op.op);
      if (elu == nullptr)
         return Decline(ctx, "expected ROperator_Elu<float>");
      alpha = static_cast<double>(elu->GetAlpha());
   } else if (fOp == EOp::Selu) {
      const auto *selu = dynamic_cast<const ROperator_Selu<float> *>(&ctx.op.op);
      if (selu == nullptr)
         return Decline(ctx, "expected ROperator_Selu<float>");
      alpha = static_cast<double>(selu->GetAlpha());
      gamma = static_cast<double>(selu->GetGamma());
   }
   const std::size_t length = ConvertShapeToLength(ctx.Graph().Shape(ctx.op.Output(0)));
   auto op = std::make_unique<ROperator_QuantizedUnary>(
      fOp, decision.inputs[0], decision.outputs[0].tensor, QuantStorePlan::For(decision.outputs[0]), length, alpha,
      gamma);
   op->fName = ctx.op.op.Name();
   rewriter.Replace(ctx.op.index, std::move(op));
   return true;
}

} // namespace SOFIE
