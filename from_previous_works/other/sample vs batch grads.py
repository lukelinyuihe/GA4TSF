import copy
import torch
import torch.nn as nn
from torch.func import functional_call, grad, vmap


# ============================================================
# 1. 可记录 Dropout Mask 的 Dropout
# ============================================================

class TrackableDropout(nn.Module):

    def __init__(self, p=0.5):
        super().__init__()

        self.p = p

        # 仅用于普通 forward 下查看 mask
        self.last_mask = None

    def forward(
        self,
        x,
        fixed_mask=None,
    ):

        # ----------------------------------------------------
        # eval：不使用 Dropout
        # ----------------------------------------------------

        if not self.training:
            return x

        keep_prob = 1.0 - self.p

        # ----------------------------------------------------
        # 第四组：显式指定 Mask
        # ----------------------------------------------------

        if fixed_mask is not None:

            mask = fixed_mask

        # ----------------------------------------------------
        # 正常 Dropout
        # ----------------------------------------------------

        else:

            mask = (
                torch.rand_like(x)
                < keep_prob
            ).to(x.dtype)

        # 记录最近一次使用的 mask
        self.last_mask = mask.detach().clone()

        # inverted dropout
        return x * mask / keep_prob


# ============================================================
# 2. 测试模型
#
# 注意：
# 这里故意去掉 ReLU。
#
# 这样我们可以直接从 dropout 前后的结果得到 mask，
# 也不会因为 ReLU 自己产生 0 而干扰 mask 判断。
# ============================================================

class TestModel(nn.Module):

    def __init__(
        self,
        input_dim=10,
        hidden_dim=16,
        num_classes=4,
    ):
        super().__init__()

        self.fc1 = nn.Linear(
            input_dim,
            hidden_dim,
        )

        self.dropout = TrackableDropout(
            p=0.5
        )

        self.fc2 = nn.Linear(
            hidden_dim,
            num_classes,
        )

    def forward(
        self,
        x,
        fixed_dropout_mask=None,
    ):

        x = self.fc1(x)

        x = self.dropout(
            x,
            fixed_dropout_mask,
        )

        x = self.fc2(x)

        return x


# ============================================================
# 3. RNG State 保存 / 恢复
# ============================================================

def save_rng_state(device):

    cpu_state = torch.random.get_rng_state()

    cuda_state = None

    if device.type == "cuda":

        cuda_state = (
            torch.cuda.get_rng_state(
                device
            )
        )

    return cpu_state, cuda_state


def restore_rng_state(
    rng_state,
    device,
):

    cpu_state, cuda_state = rng_state

    # ========================================================
    # 这就是第五组最核心的代码
    # ========================================================

    torch.random.set_rng_state(
        cpu_state
    )

    if (
        device.type == "cuda"
        and cuda_state is not None
    ):

        torch.cuda.set_rng_state(
            cuda_state,
            device,
        )


# ============================================================
# 4. 逐样本梯度
# ============================================================

def compute_per_sample_grads(
    model,
    criterion,
    X_batch,
    y_batch,
    randomness="different",
    fixed_dropout_mask=None,
):

    params = dict(
        model.named_parameters()
    )

    def compute_loss(
        params,
        x,
        y,
        dropout_mask=None,
    ):

        if dropout_mask is None:

            pred = functional_call(
                model,
                params,
                (
                    x.unsqueeze(0),
                ),
            )

        else:

            pred = functional_call(
                model,
                params,
                (
                    x.unsqueeze(0),
                    dropout_mask.unsqueeze(0),
                ),
            )

        return criterion(
            pred,
            y.unsqueeze(0),
        )

    grad_fn = grad(
        compute_loss
    )

    # --------------------------------------------------------
    # 第四组：显式提供 mask
    # --------------------------------------------------------

    if fixed_dropout_mask is not None:

        per_sample_grads = vmap(
            grad_fn,
            in_dims=(
                None,
                0,
                0,
                0,
            ),
            randomness="error",
        )(
            params,
            X_batch,
            y_batch,
            fixed_dropout_mask,
        )

    # --------------------------------------------------------
    # 第 1 / 2 / 3 / 5 组
    # --------------------------------------------------------

    else:

        per_sample_grads = vmap(
            grad_fn,
            in_dims=(
                None,
                0,
                0,
            ),
            randomness=randomness,
        )(
            params,
            X_batch,
            y_batch,
        )

    return per_sample_grads


# ============================================================
# 5. 逐样本梯度求平均
# ============================================================

def average_per_sample_grads(
    per_sample_grads
):

    return {
        name: grads.mean(dim=0)
        for name, grads
        in per_sample_grads.items()
    }


# ============================================================
# 6. 正常 Batch backward
# ============================================================

def compute_normal_batch_grads(
    model,
    criterion,
    X_batch,
    y_batch,
    fixed_dropout_mask=None,
):

    model.zero_grad(
        set_to_none=True
    )

    pred = model(
        X_batch,
        fixed_dropout_mask,
    )

    loss = criterion(
        pred,
        y_batch,
    )

    loss.backward()

    batch_grads = {}

    for name, param in model.named_parameters():

        if param.grad is None:

            batch_grads[name] = None

        else:

            batch_grads[name] = (
                param.grad
                .detach()
                .clone()
            )

    return (
        batch_grads,
        loss.detach(),
    )


# ============================================================
# 7. 比较两个 Batch Gradient
# ============================================================

def compare_batch_grads(
    grad_a,
    grad_b,
    atol=1e-7,
    rtol=1e-5,
):

    all_exact = True
    all_close = True

    max_abs_diff = 0.0
    max_rel_diff = 0.0

    total_squared_diff = 0.0
    total_squared_ref = 0.0

    for name in grad_a.keys():

        g1 = grad_a[name]
        g2 = grad_b[name]

        exact = torch.equal(
            g1,
            g2,
        )

        close = torch.allclose(
            g1,
            g2,
            atol=atol,
            rtol=rtol,
        )

        all_exact = (
            all_exact and exact
        )

        all_close = (
            all_close and close
        )

        abs_diff = (
            g1 - g2
        ).abs()

        max_abs_diff = max(
            max_abs_diff,
            abs_diff.max().item(),
        )

        eps = 1e-12

        rel_diff = (
            abs_diff
            /
            (g2.abs() + eps)
        )

        max_rel_diff = max(
            max_rel_diff,
            rel_diff.max().item(),
        )

        total_squared_diff += (
            (g1 - g2) ** 2
        ).sum().item()

        total_squared_ref += (
            g2 ** 2
        ).sum().item()

    l2_relative_error = (
        total_squared_diff ** 0.5
        /
        (
            total_squared_ref ** 0.5
            + 1e-12
        )
    )

    if all_exact:

        result = "完全相同"

    elif all_close:

        result = "仅有小浮点误差"

    else:

        result = "存在明显差异"

    return {
        "exact": all_exact,
        "allclose": all_close,
        "max_abs_diff": max_abs_diff,
        "max_rel_diff": max_rel_diff,
        "l2_relative_error": l2_relative_error,
        "result": result,
    }


# ============================================================
# 8. Mask 对比
# ============================================================

def compare_masks(
    mask_a,
    mask_b,
):

    if mask_a is None or mask_b is None:

        return {
            "same": None,
            "different_count": None,
            "total_count": None,
            "different_ratio": None,
        }

    same = torch.equal(
        mask_a,
        mask_b,
    )

    different_count = (
        mask_a != mask_b
    ).sum().item()

    total_count = (
        mask_a.numel()
    )

    different_ratio = (
        different_count
        / total_count
    )

    return {
        "same": same,
        "different_count": different_count,
        "total_count": total_count,
        "different_ratio": different_ratio,
    }


def print_mask_comparison(
    mask_a,
    mask_b,
    title,
):

    result = compare_masks(
        mask_a,
        mask_b,
    )

    print(
        f"  {title}:"
    )

    if result["same"] is None:

        print(
            "    Mask 无法获取"
        )

        return

    print(
        f"    完全相同: {result['same']}"
    )

    print(
        f"    不同元素: "
        f"{result['different_count']}/"
        f"{result['total_count']} "
        f"("
        f"{result['different_ratio'] * 100:.2f}%"
        ")"
    )


# ============================================================
# 9. 为了观察实际 Dropout Mask：
#
# 单独执行一次与梯度路径相同的 forward。
#
# 这里不是用它计算梯度，只用于观察 mask。
# ============================================================

def capture_per_sample_masks(
    model,
    X_batch,
    randomness,
):

    model.zero_grad(
        set_to_none=True
    )

    params = dict(
        model.named_parameters()
    )

    def forward_one(
        params,
        x,
    ):

        pred = functional_call(
            model,
            params,
            (
                x.unsqueeze(0),
            ),
        )

        # model.dropout.last_mask
        # 不适合作为 vmap 的输出，因此这里通过
        # dropout 前后的关系在 forward 中单独捕获。
        return pred

    # --------------------------------------------------------
    # 为了真正得到 vmap 使用的 mask，
    # 这里重新设计一个临时 forward：
    # 直接计算 fc1 -> mask -> fc2
    # --------------------------------------------------------

    fc1_weight = params["fc1.weight"]
    fc1_bias = params["fc1.bias"]

    fc2_weight = params["fc2.weight"]
    fc2_bias = params["fc2.bias"]

    p = model.dropout.p
    keep_prob = 1.0 - p

    def one_sample(
        params,
        x,
    ):

        h = torch.nn.functional.linear(
            x.unsqueeze(0),
            fc1_weight,
            fc1_bias,
        )

        mask = (
            torch.rand_like(h)
            < keep_prob
        ).to(h.dtype)

        h_drop = (
            h * mask / keep_prob
        )

        out = torch.nn.functional.linear(
            h_drop,
            fc2_weight,
            fc2_bias,
        )

        return mask.squeeze(0), out

    # --------------------------------------------------------
    # 注意：
    # 这里只用于 diagnostic。
    # --------------------------------------------------------

    masks, outputs = vmap(
        one_sample,
        in_dims=(None, 0),
        randomness=randomness,
    )(
        params,
        X_batch,
    )

    return masks


# ============================================================
# 10. 普通 Batch 的实际 Dropout Mask
# ============================================================

def capture_batch_mask(
    model,
    X_batch,
):

    model.zero_grad(
        set_to_none=True
    )

    # forward 一次
    _ = model(
        X_batch
    )

    return (
        model.dropout.last_mask
        .detach()
        .clone()
    )


# ============================================================
# 11. 第 2 / 3 / 5 组 Mask 诊断
# ============================================================

def run_mask_diagnostic(
    model,
    X_batch,
    randomness,
    reset_rng=False,
):

    device = X_batch.device

    # ========================================================
    # 如果需要固定 RNG：
    #
    # 先保存 RNG state
    # ========================================================

    rng_state = None

    if reset_rng:

        rng_state = save_rng_state(
            device
        )

    # ========================================================
    # per-sample 路径的 Mask
    # ========================================================

    per_sample_masks = (
        capture_per_sample_masks(
            model,
            X_batch,
            randomness,
        )
    )

    # ========================================================
    # 第五组核心：
    #
    # 恢复 RNG state
    # ========================================================

    if reset_rng:

        restore_rng_state(
            rng_state,
            device,
        )

    # ========================================================
    # Batch 路径的 Mask
    # ========================================================

    batch_mask = (
        capture_batch_mask(
            model,
            X_batch,
        )
    )

    # ========================================================
    # 比较
    # ========================================================

    print_mask_comparison(
        per_sample_masks,
        batch_mask,
        "per-sample Mask vs Batch Mask",
    )

    return (
        per_sample_masks,
        batch_mask,
    )


# ============================================================
# 12. 单组实验
# ============================================================

def run_experiment(
    group_name,
    model,
    criterion,
    X_batch,
    y_batch,
    randomness=None,
    train_mode=False,
    fixed_mask=False,
    reset_rng=False,
    show_mask=False,
    num_steps=10,
):

    print("\n")
    print("=" * 90)
    print(group_name)
    print("=" * 90)

    results = []

    B = X_batch.shape[0]

    hidden_dim = (
        model.fc1.out_features
    )

    device = X_batch.device

    # ========================================================
    # 第五组：打印 RNG 核心代码
    # ========================================================

    if reset_rng:

        print(
            "\n[固定 RNG 的核心逻辑]"
        )

        print(
            "rng_state = save_rng_state(device)"
        )

        print(
            "# 方法1：per-sample gradient"
        )

        print(
            "restore_rng_state(rng_state, device)"
        )

        print(
            "# 方法2：normal batch backward"
        )

        print(
            "\n实际执行："
        )

        print(
            "rng_state = torch.random.get_rng_state()"
        )

        if device.type == "cuda":

            print(
                "cuda_rng_state = "
                "torch.cuda.get_rng_state(device)"
            )

        print(
            "..."
        )

        print(
            "torch.random.set_rng_state(rng_state)"
        )

        if device.type == "cuda":

            print(
                "torch.cuda.set_rng_state("
                "cuda_rng_state, device)"
            )

        print()

    # ========================================================
    # 10 次
    # ========================================================

    for step in range(num_steps):

        if train_mode:
            model.train()
        else:
            model.eval()

        fixed_dropout_mask = None

        # ====================================================
        # 第四组
        # ====================================================

        if fixed_mask:

            keep_prob = (
                1.0 - model.dropout.p
            )

            fixed_dropout_mask = (
                torch.rand(
                    B,
                    hidden_dim,
                    device=device,
                )
                < keep_prob
            ).to(
                X_batch.dtype
            )

        # ====================================================
        # 第五组：
        # 保存 RNG state
        # ====================================================

        rng_state = None

        if reset_rng:

            rng_state = save_rng_state(
                device
            )

        # ====================================================
        # 方法 1
        # ====================================================

        per_sample_grads = (
            compute_per_sample_grads(
                model=model,
                criterion=criterion,
                X_batch=X_batch,
                y_batch=y_batch,
                randomness=randomness,
                fixed_dropout_mask=
                    fixed_dropout_mask,
            )
        )

        averaged_grads = (
            average_per_sample_grads(
                per_sample_grads
            )
        )

        # ====================================================
        # 第五组：
        # 恢复 RNG
        # ====================================================

        if reset_rng:

            restore_rng_state(
                rng_state,
                device
            )

        # ====================================================
        # 方法 2
        # ====================================================

        if train_mode:
            model.train()
        else:
            model.eval()

        normal_grads, loss = (
            compute_normal_batch_grads(
                model=model,
                criterion=criterion,
                X_batch=X_batch,
                y_batch=y_batch,
                fixed_dropout_mask=
                    fixed_dropout_mask,
            )
        )

        # ====================================================
        # 梯度比较
        # ====================================================

        comparison = (
            compare_batch_grads(
                averaged_grads,
                normal_grads,
            )
        )

        results.append(
            comparison
        )

        print(
            f"Step {step + 1:2d} | "
            f"{comparison['result']:<10} | "
            f"max_abs="
            f"{comparison['max_abs_diff']:.3e} | "
            f"max_rel="
            f"{comparison['max_rel_diff']:.3e} | "
            f"L2_rel="
            f"{comparison['l2_relative_error']:.3e}"
        )

        # ====================================================
        # Mask 对比
        #
        # 只打印第 1 步，避免输出太多。
        # ====================================================

        if (
            show_mask
            and step == 0
        ):

            print(
                "\n  Mask 对比（第 1 步）："
            )

            if fixed_mask:

                # 第四组不需要做这个诊断
                pass

            else:

                run_mask_diagnostic(
                    model=model,
                    X_batch=X_batch,
                    randomness=randomness,
                    reset_rng=reset_rng,
                )

    # ========================================================
    # 汇总
    # ========================================================

    exact_count = sum(
        r["exact"]
        for r in results
    )

    close_count = sum(
        r["allclose"]
        for r in results
    )

    max_abs = max(
        r["max_abs_diff"]
        for r in results
    )

    max_rel = max(
        r["max_rel_diff"]
        for r in results
    )

    max_l2 = max(
        r["l2_relative_error"]
        for r in results
    )

    print("-" * 90)

    print(
        f"10步汇总 | "
        f"完全相同={exact_count}/10 | "
        f"allclose={close_count}/10 | "
        f"max_abs={max_abs:.3e} | "
        f"max_rel={max_rel:.3e} | "
        f"L2_rel={max_l2:.3e}"
    )

    return results


# ============================================================
# 13. 主程序
# ============================================================

def main():

    torch.manual_seed(1234)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            1234
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"Device: {device}"
    )

    # --------------------------------------------------------
    # 数据
    # --------------------------------------------------------

    B = 8

    input_dim = 10

    hidden_dim = 16

    num_classes = 4

    X_batch = torch.randn(
        B,
        input_dim,
        device=device,
    )

    y_batch = torch.randint(
        0,
        num_classes,
        (B,),
        device=device,
    )

    criterion = (
        nn.CrossEntropyLoss(
            reduction="mean"
        )
    )

    base_model = TestModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
    ).to(device)

    # ========================================================
    # 第一组
    # ========================================================

    run_experiment(
        "第一组：关闭 Dropout",
        copy.deepcopy(base_model),
        criterion,
        X_batch,
        y_batch,
        randomness="different",
        train_mode=False,
        fixed_mask=False,
        reset_rng=False,
        show_mask=False,
    )

    # ========================================================
    # 第二组
    # ========================================================

    run_experiment(
        "第二组：开启 Dropout + randomness='different'",
        copy.deepcopy(base_model),
        criterion,
        X_batch,
        y_batch,
        randomness="different",
        train_mode=True,
        fixed_mask=False,
        reset_rng=False,
        show_mask=True,
    )

    # ========================================================
    # 第三组
    # ========================================================

    run_experiment(
        "第三组：开启 Dropout + randomness='same'",
        copy.deepcopy(base_model),
        criterion,
        X_batch,
        y_batch,
        randomness="same",
        train_mode=True,
        fixed_mask=False,
        reset_rng=False,
        show_mask=True,
    )

    # ========================================================
    # 第四组
    # ========================================================

    run_experiment(
        "第四组：开启 Dropout + 显式使用相同 Mask",
        copy.deepcopy(base_model),
        criterion,
        X_batch,
        y_batch,
        randomness=None,
        train_mode=True,
        fixed_mask=True,
        reset_rng=False,
        show_mask=False,
    )

    # ========================================================
    # 第五组 5a
    # ========================================================

    run_experiment(
        "第五组 5a：开启 Dropout + 固定 RNG + randomness='different'",
        copy.deepcopy(base_model),
        criterion,
        X_batch,
        y_batch,
        randomness="different",
        train_mode=True,
        fixed_mask=False,
        reset_rng=True,
        show_mask=True,
    )

    # ========================================================
    # 第五组 5b
    # ========================================================

    run_experiment(
        "第五组 5b：开启 Dropout + 固定 RNG + randomness='same'",
        copy.deepcopy(base_model),
        criterion,
        X_batch,
        y_batch,
        randomness="same",
        train_mode=True,
        fixed_mask=False,
        reset_rng=True,
        show_mask=True,
    )


if __name__ == "__main__":
    main()