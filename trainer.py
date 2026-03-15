import os
import time
import copy
import numpy as np
import torch

from utils.util import get_logger
from utils.metrics import All_Metrics


def record_loss(loss_file, loss):
    with open(loss_file, "a") as file:
        file.write("{:.4f}\n".format(loss))


class Trainer:
    def __init__(
        self,
        args,
        aljste_model,
        trend_discriminator,
        correlation_discriminator,
        train_loader,
        val_loader,
        test_loader,
        scaler,
        norm_dis_matrix,
        generator_loss,
        discriminator_loss,
        optimizer_aljste,
        optimizer_trend,
        optimizer_correlation,
        scheduler_aljste,
        scheduler_trend,
        scheduler_correlation,
    ):
        self.args = args
        self.num_nodes = args.num_nodes

        self.aljste_model = aljste_model
        self.trend_discriminator = trend_discriminator
        self.correlation_discriminator = correlation_discriminator

        self.generator_loss = generator_loss
        self.discriminator_loss = discriminator_loss

        self.optimizer_aljste = optimizer_aljste
        self.optimizer_trend = optimizer_trend
        self.optimizer_correlation = optimizer_correlation

        self.scheduler_aljste = scheduler_aljste
        self.scheduler_trend = scheduler_trend
        self.scheduler_correlation = scheduler_correlation

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.scaler = scaler
        self.norm_dis_matrix = norm_dis_matrix

        self.train_per_epoch = len(train_loader)
        if val_loader is not None:
            self.val_per_epoch = len(val_loader)

        self.best_path = os.path.join(self.args.log_dir, "best_model.pth")
        self.loss_figure_path = os.path.join(self.args.log_dir, "loss.png")

        os.makedirs(args.log_dir, exist_ok=True)
        self.logger = get_logger(args.log_dir, name=args.model, debug=args.debug)
        self.logger.info(f"Experiment log path in: {args.log_dir}")
        self.logger.info(f"Argument: {args}")
        for arg, value in sorted(vars(args).items()):
            self.logger.info(f"{arg}: {value}")

    def train_epoch(self, epoch):
        self.aljste_model.train()

        total_aljste_loss = 0.0
        total_trend_loss = 0.0
        total_correlation_loss = 0.0

        for batch_idx, (data, target) in enumerate(self.train_loader):
            batch_size = data.shape[0]

            use_cuda = torch.cuda.is_available()

            valid_trend = torch.autograd.Variable(
                tensor_float(batch_size * (self.args.lag + self.args.horizon), 1).fill_(1.0),
                requires_grad=False,
            )

            valid_correlation = torch.autograd.Variable(
                tensor_float(batch_size * self.args.num_nodes, 1).fill_(1.0),
                requires_grad=False,
            )
            fake_correlation = torch.autograd.Variable(
                tensor_float(batch_size * self.args.num_nodes, 1).fill_(0.0),
                requires_grad=False,
            )

            self.optimizer_aljste.zero_grad()

            prediction = self.aljste_model(data, self.norm_dis_matrix)

            if self.args.real_value and self.args.dataset.lower() not in ["metr-la", "pems-bay"]:
                label = self.scaler.inverse_transform(label)
            elif self.args.real_value and self.args.dataset.lower() in ["metr-la", "pems-bay"]:
                prediction = self.scaler.inverse_transform(prediction)

            if self.args.dataset.lower() in ["metr-la", "pems-bay"]:
                data = data[:, :, :, :1]

            fake_sequence = (
                torch.cat((data, self.scaler.transform(prediction)), dim=1)
                if self.args.real_value
                else torch.cat((data, prediction), dim=1)
            )
            true_sequence = (
                torch.cat((data, self.scaler.transform(label)), dim=1)
                if self.args.real_value
                else torch.cat((data, label), dim=1)
            )
            fake_correlation_input = self.scaler.transform(prediction) if self.args.real_value else prediction
            true_correlation_input = self.scaler.transform(label) if self.args.real_value else label

            aljste_loss = (
                self.generator_loss(prediction.cuda(), label)
                + 0.01 * self.discriminator_loss(self.trend_discriminator(fake_sequence), valid_trend)
                + self.discriminator_loss(
                    self.correlation_discriminator(fake_correlation_input),
                    valid_correlation,
                )
            )
            aljste_loss.backward()

            if self.args.grad_norm:
                torch.nn.utils.clip_grad_norm_(self.aljste_model.parameters(), self.args.max_grad_norm)

            self.optimizer_aljste.step()
            total_aljste_loss += aljste_loss.item()

            self.optimizer_trend.zero_grad()
            trend_real_loss = self.discriminator_loss(self.trend_discriminator(true_sequence), valid_trend)
            trend_fake_loss = self.discriminator_loss(self.trend_discriminator(fake_sequence.detach()), fake_trend)
            trend_loss = 0.5 * (trend_real_loss + trend_fake_loss)
            trend_loss.backward()
            self.optimizer_trend.step()
            total_trend_loss += trend_loss.item()

            self.optimizer_correlation.zero_grad()
            correlation_real_loss = self.discriminator_loss(
                self.correlation_discriminator(true_correlation_input),
                valid_correlation,
            )
            correlation_fake_loss = self.discriminator_loss(
                self.correlation_discriminator(fake_correlation_input.detach()),
                fake_correlation,
            )
            correlation_loss = 0.5 * (correlation_real_loss + correlation_fake_loss)
            correlation_loss.backward()
            self.optimizer_correlation.step()
            total_correlation_loss += correlation_loss.item()

            if batch_idx % self.args.log_step == 0:
                self.logger.info(
                    "Train Epoch {}: {}/{} AL-JSTE Loss: {:.6f} Trend Discriminator Loss: {:.6f} Correlation Discriminator Loss: {:.6f}".format(
                        epoch,
                        batch_idx,
                        self.train_per_epoch,
                        aljste_loss.item(),
                        trend_loss.item(),
                        correlation_loss.item(),
                    )
                )

        train_aljste_loss = total_aljste_loss / self.train_per_epoch
        train_trend_loss = total_trend_loss / self.train_per_epoch
        train_correlation_loss = total_correlation_loss / self.train_per_epoch

        self.logger.info(
            "**********Train Epoch {}: Averaged AL-JSTE Loss: {:.6f}, Averaged Trend Discriminator Loss: {:.6f}, Averaged Correlation Discriminator Loss: {:.6f}".format(
                epoch,
                train_aljste_loss,
                train_trend_loss,
                train_correlation_loss,
            )
        )

        if self.args.lr_decay:
            self.scheduler_aljste.step()
            self.scheduler_trend.step()
            self.scheduler_correlation.step()

        return train_aljste_loss, train_trend_loss, train_correlation_loss

    def val_epoch(self, epoch, val_dataloader):
        self.aljste_model.eval()
        total_val_loss = 0.0

        with torch.no_grad():
            for data, target in val_dataloader:
                data = data[..., : self.args.input_dim]
                label = target[..., : self.args.output_dim]
                prediction = self.aljste_model(data, self.norm_dis_matrix)

                if self.args.real_value and self.args.dataset.lower() not in ["metr-la", "pems-bay"]:
                    label = self.scaler.inverse_transform(label)
                elif self.args.real_value and self.args.dataset.lower() in ["metr-la", "pems-bay"]:
                    prediction = self.scaler.inverse_transform(prediction)

                loss = self.generator_loss(prediction.cuda(), label)
                if not torch.isnan(loss):
                    total_val_loss += loss.item()

        val_loss = total_val_loss / len(val_dataloader)
        self.logger.info("**********Val Epoch {}: average Loss: {:.6f}".format(epoch, val_loss))
        return val_loss

    def train(self):
        best_model = None
        best_loss = float("inf")
        not_improved_count = 0

        loss_file = f"{self.args.model}_{self.args.dataset}_val_loss.txt"
        if os.path.exists(loss_file):
            os.remove(loss_file)

        start_time = time.time()

        for epoch in range(1, self.args.epochs + 1):
            train_aljste_loss, train_trend_loss, train_correlation_loss = self.train_epoch(epoch)

            val_dataloader = self.test_loader if self.val_loader is None else self.val_loader
            val_epoch_loss = self.val_epoch(epoch, val_dataloader)
            record_loss(loss_file, val_epoch_loss)

            if (
                train_aljste_loss > 1e6
                or train_trend_loss > 1e6
                or train_correlation_loss > 1e6
            ):
                self.logger.warning("Gradient explosion detected. Ending...")
                break

            if val_epoch_loss < best_loss:
                best_loss = val_epoch_loss
                not_improved_count = 0
                best_model = copy.deepcopy(self.aljste_model.state_dict())
                self.logger.info("*********************************Current best model saved!")
            else:
                not_improved_count += 1

            if self.args.early_stop and not_improved_count == self.args.early_stop_patience:
                self.logger.info(
                    "Validation performance didn't improve for {} epochs! Training stops!".format(
                        self.args.early_stop_patience
                    )
                )

        training_time = time.time() - start_time
        self.logger.info(
            "Total training time: {:.4f}min, best loss: {:.6f}".format(training_time / 60, best_loss)
        )

        self.aljste_model.load_state_dict(best_model)
        self.save_checkpoint()
        self.test(
            self.aljste_model,
            self.norm_dis_matrix,
            self.args,
            self.test_loader,
            self.scaler,
            self.logger,
        )

    def save_checkpoint(self):
        state = {
            "state_dict": self.aljste_model.state_dict(),
            "optimizer": self.optimizer_aljste.state_dict(),
            "config": self.args,
        }
        torch.save(state, self.best_path)
        self.logger.info(f"Saving current best model to {self.best_path}")

    @staticmethod
    def test(model, norm_dis_matrix, args, data_loader, scaler, logger, path=None):
        if path is not None:
            check_point = torch.load(os.path.join(path, "best_model.pth"))
            state_dict = check_point["state_dict"]
            args = check_point["config"]
            model.load_state_dict(state_dict)
            model.to(args.device)

        model.eval()
