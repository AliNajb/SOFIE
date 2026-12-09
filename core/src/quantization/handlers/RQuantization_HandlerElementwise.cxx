#include "SOFIE/quantization/handlers/RQuantization_Handlers.hxx"

#include "SOFIE/quantization/handlers/RQuantization_HandlerSupport.hxx"
#include "SOFIE/quantization/lowered/ROperator_QuantizedElementwise.hxx"

namespace SOFIE {

namespace {

// Static-shaped, non-folded binary ops up to rank 8 can lower to ROperator_QuantizedElementwise;
// dynamic/shape tensors or folded constants stay on the float path.
bool CanLowerElementwise(const QuantContext &ctx)
{
   if (ctx.op.InputCount() != 2 || ctx.op.OutputCount() != 1 || ctx.op.op.IsOutputConstant())
      return false;
   const auto &model = ctx.Graph().Model();
   for (const std::string &t : {ctx.op.Input(0), ctx.op.Input(1), ctx.op.Output(0)})
      if (model.IsDynamicTensor(t) || model.IsDimInputTensor(t) || model.IsShapeTensor(t))
         return false;
   const auto &outShape = ctx.Graph().Shape(ctx.op.Output(0));
   return outShape.size() <= 8 && ConvertShapeToLength(outShape) > 0;
}

} // namespace

// Accepts each operand in the form it arrives in; codes on any kernel grid are read
// independently of the other operand.
QuantForms ElementwiseHandler::AcceptedInputForms(const QuantContext &ctx, std::size_t input) const
{
   if (!CanLowerElementwise(ctx))
      return {EQuantForm::Float};
   const auto &state = ctx.op.InputState(input);
   if (!state.HasGrid() || !IsKernelGrid(*state.spec))
      return {EQuantForm::Float};
   return {EQuantForm::Codes, EQuantForm::Float};
}

// Offers any kernel grid for the output, since the result is computed in double.
QuantForms ElementwiseHandler::OfferedOutputForms(const QuantContext &ctx, std::size_t, const QuantSpec &target) const
{
   if (!CanLowerElementwise(ctx) || !IsKernelGrid(target))
      return {EQuantForm::Float};
   return {EQuantForm::Codes, EQuantForm::Snapped, EQuantForm::Float};
}

bool ElementwiseHandler::Lower(const QuantContext &ctx, const LoweringDecision &decision, QuantRewriter &rewriter) const
{
   if (!CanLowerElementwise(ctx) || decision.inputs.size() != 2 || decision.outputs.size() != 1)
      return false;
   const auto &graph = ctx.Graph();
   auto op = std::make_unique<ROperator_QuantizedElementwise>(
      fOp, decision.inputs[0], decision.inputs[1], decision.outputs[0].tensor,
      QuantStorePlan::For(decision.outputs[0]), graph.Shape(ctx.op.Input(0)), graph.Shape(ctx.op.Input(1)),
      graph.Shape(ctx.op.Output(0)));
   op->fName = ctx.op.op.Name();
   rewriter.Replace(ctx.op.index, std::move(op));
   return true;
}

} // namespace SOFIE
