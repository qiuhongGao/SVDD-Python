# 实现了一个基于DROCC(Deep Robust One-Class Classification)的异常检测训练器
#User:LiXinyu
from src.base.base_trainer_drocc import BaseTrainerDrocc
from src.base.base_dataset import BaseADDataset
from src.base.base_net import BaseNet
from src.networks.main import get_weight,get_parameter
from src.optim.early_stopping import EarlyStopping
from sklearn.metrics import roc_auc_score, accuracy_score
from torch.utils.data.dataloader import DataLoader
from sklearn.metrics import roc_auc_score
from sklearn.metrics import recall_score
import os
import logging
import math
import time
import torch
import torch.optim as optim
import numpy as np

import matplotlib.pyplot as plt

plt.rcParams['text.usetex'] = True

class AD_DeepSSLM_Trainer(BaseTrainerDrocc):
    # 1. 核心功能与参数
    # 1.1 初始化参数
    def __init__(self, deta, radius, nu: float, nu1: float, nu2: float, mu:float, net_name: str,
                 optimizer_name: str = 'adam', lr: float = 0.001, n_epochs: int = 150,
                 only_ce_epochs: int = 50, ascent_step_size: float = 0.001, ascent_num_steps: int = 50,
                 lr_milestones: tuple = (), batch_size: int = 128, weight_decay: float = 1e-6, device: str = 'cuda',
                 n_jobs_dataloader: int = 0):
        """
        deta和radius：定义对抗样本生成区域（R到deta*R之间的环形区域）
        nu/nu1/nu2：控制正常/异常样本约束强度的超参数
        mu：对抗损失的权重系数
        ascent_step_size和ascent_num_steps：对抗样本生成的步长和步数
        """
        super().__init__(net_name, optimizer_name, lr, n_epochs, only_ce_epochs, lr_milestones,
                         batch_size, ascent_step_size, ascent_num_steps, weight_decay, device,
                         n_jobs_dataloader)

        # Deep ASSLM参数
        self.alpha = torch.tensor(0.001)  # 参数α
        self.beta = torch.tensor(0)  # 参数β
        self.gamma = torch.tensor(0)  # 参数γ
        self.nu = nu  # 参数ν
        self.nu1 = nu1  # 参数ν1
        self.nu2 = nu2  # 参数ν2
        self.mu  = mu   #参数mu
        self.deta = deta
        self.radius = radius

        # 优化参数
        self.warm_up_n_epochs = 5  # 在更新拉格朗日乘子之前的训练轮数

        # 结果
        self.train_time = None  # 训练时间
        self.train_acces = None  # 训练集上的ACC值
        self.test_auc = None  # 测试集上的AUC值
        self.test_acc = None  # 测试集上的ACC值
        self.test_time = None  # 测试时间
        self.test_scores = None  # 测试得分

    # 2. 训练流程
    # 2.1 主训练循环
    def train(self, dataset: BaseADDataset, net: BaseNet):
        logger = logging.getLogger()
        # 初始化设置
        # 设置网络的设备
        net = net.to(self.device)

        # 获取训练数据加载器 - 只使用正常样本
        train_loader, _, test_loader = dataset.loaders(batch_size=self.batch_size, num_workers=self.n_jobs_dataloader)

        # 设置优化器（目前使用Adam优化器）
        optimizer = optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay,
                               amsgrad=self.optimizer_name == 'amsgrad')

        # 设置学习率调度器
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=self.lr_milestones, gamma=0.1)

        # 训练过程
        logger.info('Starting training...')
        start_time = time.time()
        self.epochs = []
        self.train_losses = []
        self.train_auces = []
        self.train_acces = []
        self.eval_losses = []
        self.eval_auces = []
        self.eval_acces = []

        save_path = "log"
        early_stopping = EarlyStopping(save_path)

        net.train()
        for epoch in range(self.n_epochs):
            if epoch in self.lr_milestones:
                logger.info('  LR scheduler: new learning rate is %g' % float(scheduler.get_last_lr()[0]))

            self.epochs.append(epoch + 1)
            loss_epoch = 0.0
            loss0_epoch = 0.0
            loss1_epoch = 0.0
            loss2_epoch = 0.0
            loss3_epoch = 0.0
            net_loss_epoch = 0.0
            n_batches = 0
            adv_num = 0
            epoch_start_time = time.time()

            train_X = ()
            phi_X = ()
            train_scores = ()
            train_labels = ()

            for data in train_loader:
                inputs, labels, _ = data
                # 只使用正常样本 (label = 0)
                normal_mask = (labels == 0)
                inputs_normal = inputs[normal_mask]
                labels_normal = labels[normal_mask]
                
                if inputs_normal.size(0) == 0:
                    continue
                    
                inputs_normal = inputs_normal.to(self.device)
                
                # 将网络参数的梯度归零
                optimizer.zero_grad()
                
                # 前向传播
                phi_x_normal, outputs_normal = net(inputs_normal)
                
                # 获取网络参数
                last_layer_para = get_parameter(self.net_name)
                weight, bias, rho = last_layer_para(net)
                
                # 计算正常样本的距离 - 约束在半径R内
                dist_normal = torch.norm(phi_x_normal + weight / 2, dim=1).pow(2)
                R = 1 - bias  # 半径R
                
                # 正常样本损失 - 约束在球心附近
                loss0 = (1 / self.nu1) * torch.mean(torch.max(torch.zeros_like(dist_normal), dist_normal - R))
                
                # 正则化损失
                weight_norm = get_weight(self.net_name)
                weight_sum = weight_norm(net)
                loss2 = 1 - bias - self.nu * rho + self.alpha * (torch.sum(torch.square(weight), dim=1) - 4) + \
                        self.beta * (bias - 1) - self.gamma * rho + (self.weight_decay / 2) * weight_sum
                
                # 基础损失
                loss = loss0 + loss2
                
                # 对抗损失计算（在only_ce_epochs之后）
                if epoch >= self.only_ce_epochs:
                    loss3, adv_num, adv_samples = self.one_class_adv_loss(inputs_normal, net)
                    loss3_epoch += loss3.item()
                    net_Loss = loss + self.mu * loss3
                    
                    # 合并正常样本和对抗样本用于评估
                    combined_inputs = torch.cat([inputs_normal, adv_samples], dim=0)
                    combined_labels = torch.cat([labels_normal, torch.ones(adv_samples.size(0))], dim=0)  # 对抗样本标记为1
                else:
                    net_Loss = loss
                    combined_inputs = inputs_normal
                    combined_labels = labels_normal

                net_Loss.backward(retain_graph=True)
                optimizer.step()

                loss0_epoch += loss0.item()
                loss2_epoch += loss2.item()
                loss_epoch += loss.item()
                net_loss_epoch += net_Loss.item()
                n_batches += 1

                # 计算训练指标
                combined_inputs = combined_inputs.to(self.device)
                phi_x_combined, _ = net(combined_inputs)
                
                # 计算异常分数
                dist_combined = torch.norm(phi_x_combined + weight / 2, dim=1).pow(2)
                R_bar = torch.sqrt(1 - bias + rho)  # 大球半径
                threshold = R_bar.pow(2)  # 阈值
                train_score = dist_combined - threshold
                
                # 存储数据用于后续计算
                X_batch = combined_inputs.view(combined_inputs.size(0), -1)
                train_X += (X_batch.cpu().data.numpy(),)
                phi_batch = phi_x_combined.view(phi_x_combined.size(0), -1)
                phi_X += (phi_batch.cpu().data.numpy(),)
                train_labels += (combined_labels.cpu().data.numpy(),)
                train_scores += (train_score.cpu().data.numpy(),)

            # 计算训练指标
            self.train_X = np.concatenate(train_X)
            self.train_labels = np.concatenate(train_labels)
            self.phi_X = np.concatenate(phi_X)
            train_scores = np.concatenate(train_scores)
            
            # 计算AUC和ACC
            if epoch < self.only_ce_epochs:
                # 只有正常样本时，AUC设为0.5
                train_auces = 0.5
                train_acces = 1.0  # 所有都是正常样本
            else:
                train_auces = roc_auc_score(self.train_labels, train_scores)
                train_predict = np.ones(train_scores.shape[0])
                train_predict[train_scores < 0] = 0
                train_acces = accuracy_score(self.train_labels, train_predict)
            
            self.train_auces.append(train_auces)
            self.train_acces.append(train_acces)
            self.train_losses.append(net_loss_epoch / n_batches)

            # 更新拉格朗日乘子
            if epoch >= self.warm_up_n_epochs:
                alpha_grad = torch.sum(weight ** 2, dim=1) - 4
                self.alpha.data = self.alpha + self.lr * alpha_grad
                weight = self.project_weight(weight)
                
                beta_grad = bias - 1
                beta = self.beta.clone() + self.lr * beta_grad
                epsilon = 1e-10
                self.beta.data = torch.clamp(beta, max=-epsilon)
                
                gamma = self.gamma.clone() - self.lr * rho
                self.gamma.data = torch.clamp(gamma, min=epsilon)

            # 测试阶段
            net.eval()
            with torch.no_grad():
                eval_loss = 0
                eval_labels = ()
                eval_scores = ()
                
                for data in test_loader:
                    test_input, test_label, _ = data
                    test_input = test_input.to(self.device)
                    
                    test_phi, _ = net(test_input)
                    
                    # 计算测试分数
                    last_layer_para = get_parameter(self.net_name)
                    test_weight, test_bias, test_rho = last_layer_para(net)
                    test_dist = torch.norm(test_phi + test_weight / 2, dim=1).pow(2)
                    test_R_bar = torch.sqrt(1 - test_bias + test_rho)
                    test_threshold = test_R_bar.pow(2)
                    test_scores = test_dist - test_threshold
                    
                    eval_labels += (test_label.cpu().numpy(),)
                    eval_scores += (test_scores.cpu().numpy(),)

                eval_labels = np.concatenate(eval_labels)
                eval_scores = np.concatenate(eval_scores)
                
                eval_auces = roc_auc_score(eval_labels, eval_scores)
                eval_predict = np.ones(eval_scores.shape[0])
                eval_predict[eval_scores < 0] = 0
                eval_acces = accuracy_score(eval_labels, eval_predict)
                
                self.eval_auces.append(eval_auces)
                self.eval_acces.append(eval_acces)
                self.eval_losses.append(eval_loss / len(test_loader) if len(test_loader) > 0 else 0)

            # 记录每轮训练的统计信息
            epoch_train_time = time.time() - epoch_start_time
            
            # 打印六个指标
            logger.info('Epoch {}/{}\t Time: {:.3f}\t Train Loss: {:.6f}\t Test Loss: {:.6f}\t '
                       'Train AUC: {:.4f}\t Test AUC: {:.4f}\t Train ACC: {:.4f}\t Test ACC: {:.4f}'
                       .format(epoch + 1, self.n_epochs, epoch_train_time,
                              self.train_losses[-1], self.eval_losses[-1],
                              self.train_auces[-1], self.eval_auces[-1],
                              self.train_acces[-1], self.eval_acces[-1]))
            
            # 调试信息
            if epoch >= self.only_ce_epochs and adv_num > 0:
                logger.info('  Adversarial samples generated: {}, Adversarial loss: {:.6f}'
                           .format(adv_num, loss3_epoch / n_batches))
                logger.info('  Alpha: {:.6f}, Beta: {:.6f}, Gamma: {:.6f}'
                           .format(self.alpha.item(), self.beta.item(), self.gamma.item()))

            # 早停检查
            if epoch >= self.only_ce_epochs + 50:
                early_stopping(self.eval_losses[-1], net)
                if early_stopping.early_stop:
                    logger.info("Early stopping")
                    torch.save(net.state_dict(), save_path + f"best_network_AD_DeepSSLM_{self.net_name}.pth")
                    break

            net.train()

        self.train_time = time.time() - start_time
        logger.info('Training time: %.3f' % self.train_time)
        torch.save(net.state_dict(), save_path + f"best_network_AD_DeepSSLM_{self.net_name}.pth")
        logger.info('Finished training.')

        return net

    def test(self, dataset: BaseADDataset, net: BaseNet):
        logger = logging.getLogger()
        net = net.to(self.device)
        _, _, test_loader = dataset.loaders(batch_size=self.batch_size, num_workers=self.n_jobs_dataloader)

        logger.info('Starting testing...')
        start_time = time.time()
        idx_label_score = []
        net.eval()
        
        with torch.no_grad():
            test_X = ()
            for data in test_loader:
                inputs, labels, idx = data
                inputs = inputs.to(self.device)
                phi_x_test, _ = net(inputs)
                
                last_layer_para = get_parameter(self.net_name)
                weight_test, bias_test, rho_test = last_layer_para(net)
                test_dist = torch.norm(phi_x_test + weight_test / 2, dim=1).pow(2)
                test_R_bar = torch.sqrt(1 - bias_test + rho_test)
                test_threshold = test_R_bar.pow(2)
                test_scores = test_dist - test_threshold

                idx_label_score += list(zip(idx.cpu().data.numpy().tolist(),
                                          labels.cpu().data.numpy().tolist(),
                                          test_scores.cpu().data.numpy().tolist()))
                X_batch = inputs.view(inputs.size(0), -1)
                test_X += (X_batch.cpu().data.numpy(),)
                
            self.test_X = np.concatenate(test_X)
            self.test_time = time.time() - start_time
            logger.info('Testing time: %.3f' % self.test_time)

            self.test_scores = idx_label_score
            _, labels, test_scores = zip(*idx_label_score)
            self.labels = np.array(labels)
            self.scores = np.array(test_scores)
            self.predict = np.ones(self.scores.shape[0])
            self.predict[self.scores < 0] = 0
            
            self.acc = accuracy_score(self.labels, self.predict)
            self.test_auc = roc_auc_score(self.labels, self.scores)

            logger.info('Test set AUC: {:.2f}'.format(100 * self.test_auc))
            logger.info('Test set ACC: {:.2f}%'.format(100. * self.acc))
            logger.info('Finished testing.')

        return self.test_auc

    def one_class_adv_loss(self, x_train_data, net):
        """
        基于PDF算法生成对抗样本并计算损失
        只使用正常样本生成对抗样本
        """
        batch_size = x_train_data.size(0)
        
        # 在正常样本周围随机采样初始点
        x_adv = torch.randn(x_train_data.shape).to(self.device).detach().requires_grad_()
        x_adv_sampled = x_adv + x_train_data
        
        # 获取当前网络参数
        last_layer_para = get_parameter(self.net_name)
        weight, bias, rho = last_layer_para(net)
        R = 1 - bias  # 小球半径
        R_bar = torch.sqrt(1 - bias + rho)  # 大球半径
        
        for step in range(self.ascent_num_steps):
            with torch.enable_grad():
                phi_x_adv, outputs_adv = net(x_adv_sampled)
                
                # 计算距离
                dist_adv = torch.norm(phi_x_adv + weight / 2, dim=1).pow(2)
                
                # 对抗样本应该在大球外，所以最大化距离与大球半径的差
                adv_loss = -torch.mean(torch.max(torch.zeros_like(dist_adv), 
                                               dist_adv - R_bar.pow(2)))
                
                grad = torch.autograd.grad(adv_loss, [x_adv_sampled])[0]
                grad_norm = torch.norm(grad, p=2, dim=1, keepdim=True)
                epsilon = 1e-10
                grad_norm = grad_norm + epsilon
                grad_normalized = grad / grad_norm
                
            with torch.no_grad():
                x_adv_sampled.add_(self.ascent_step_size * grad_normalized)
                
            # 每10步投影一次
            if (step + 1) % 10 == 0:
                h = x_adv_sampled - x_train_data
                norm_h = torch.sqrt(torch.sum(torch.square(h), dim=tuple(range(1, h.dim()))))
                
                # 投影到环形区域 [R, deta*R]
                adv_alpha = torch.clamp(norm_h, self.radius, self.deta * self.radius).to(self.device)
                proj = (adv_alpha / norm_h).view(-1, *[1] * (h.dim() - 1))
                h = proj * h
                x_adv_sampled = x_train_data + h

        # 计算最终对抗损失
        adv_phi_x, adv_pred = net(x_adv_sampled)
        adv_dist = torch.norm(adv_phi_x + weight / 2, dim=1).pow(2)
        
        # 对抗样本损失 - 确保它们在大球外
        adv_loss = (1 / self.nu2) * torch.mean(torch.max(torch.zeros_like(adv_dist), 
                                                        R_bar.pow(2) - adv_dist))
        
        return adv_loss, batch_size, x_adv_sampled.detach()

    def project_weight(self, weight, target_norm=2):
        """将权重向量投影到范数为target_norm的球面上"""
        norm_weight = torch.norm(weight, p=2)
        if abs(norm_weight - target_norm) > 1e-6:
            weight.data = weight / norm_weight * target_norm
        return weight

    def plot_loss(self, net: BaseNet, save_dir='plots'):
        net = net.to(self.device)
        net.load_state_dict(torch.load(f'logbest_network_AD_DeepSSLM_{self.net_name}.pth'))

        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        linestyles = ['-', '--', '-.', ':', '-', '--']

        fig, ax1 = plt.subplots(figsize=(10, 6))
        ax1.plot(self.epochs, self.train_losses, color=colors[0], linestyle=linestyles[0], lw=2, label='Train Loss')
        ax1.plot(self.epochs, self.eval_losses, color=colors[1], linestyle=linestyles[1], lw=2, label='Test Loss')
        ax1.set_xlabel("Epochs")
        ax1.set_ylabel("Loss")

        ax2 = ax1.twinx()
        ax2.plot(self.epochs, self.train_auces, color=colors[2], linestyle=linestyles[2], lw=2, label='Train AUC')
        ax2.plot(self.epochs, self.eval_auces, color=colors[3], linestyle=linestyles[3], lw=2, label='Test AUC')
        ax2.plot(self.epochs, self.train_acces, color=colors[4], linestyle=linestyles[4], lw=2, label='Train ACC')
        ax2.plot(self.epochs, self.eval_acces, color=colors[5], linestyle=linestyles[5], lw=2, label='Test ACC')
        ax2.set_ylabel("AUC and ACC")

        lines, labels = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax2.legend(lines + lines2, labels + labels2, loc='upper right')

        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"AD_{self.net_name}_myplo10.pdf")
        plt.savefig(save_path, dpi=300)
        plt.show()
        print(f"Plot saved at {save_path}")