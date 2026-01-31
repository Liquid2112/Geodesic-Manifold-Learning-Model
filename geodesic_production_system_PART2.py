"""
================================================================================
PART 2: ADVANCED VISUALIZATION ENGINE
================================================================================
Production-ready plots and interactive HTML dashboards
"""

# ============================================================================
# VISUALIZATION ENGINE
# ============================================================================

class VisualizationEngine:
    """Production visualization suite."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.dpi'] = 300
        plt.rcParams['savefig.dpi'] = 300
        plt.rcParams['font.size'] = 10

    def create_3d_manifold(self, data: pd.DataFrame, manifold: Dict, 
                          trades: pd.DataFrame, filename: str = '3d_manifold.html'):
        """Create interactive 3D manifold visualization."""
        logger.info("Creating 3D manifold visualization")

        X_embedded = manifold['X_embedded']

        # Create color scale based on RQA_TT
        colors = data['rqa_TT'].values

        # Main scatter plot
        fig = go.Figure()

        # Add all points
        fig.add_trace(go.Scatter3d(
            x=X_embedded[:, 0],
            y=X_embedded[:, 1],
            z=X_embedded[:, 2],
            mode='markers',
            marker=dict(
                size=3,
                color=colors,
                colorscale='Viridis',
                colorbar=dict(title="Trapping Time (TT)"),
                opacity=0.6,
                line=dict(width=0)
            ),
            text=[f"Date: {d.date()}<br>TT: {tt:.2f}<br>Price: ${p:.2f}" 
                  for d, tt, p in zip(data.index, data['rqa_TT'], data['Close'])],
            hoverinfo='text',
            name='Market States'
        ))

        # Add trade entry points
        if len(trades) > 0:
            entry_indices = [data.index.get_loc(d) for d in trades['entry_date']]
            entry_points = X_embedded[entry_indices]

            fig.add_trace(go.Scatter3d(
                x=entry_points[:, 0],
                y=entry_points[:, 1],
                z=entry_points[:, 2],
                mode='markers',
                marker=dict(
                    size=10,
                    color='lime',
                    symbol='diamond',
                    line=dict(color='darkgreen', width=2)
                ),
                text=[f"ENTRY: {d.date()}<br>${p:.2f}" 
                      for d, p in zip(trades['entry_date'], trades['entry_price'])],
                hoverinfo='text',
                name='Trade Entries'
            ))

            # Add trade exit points
            exit_indices = [data.index.get_loc(d) for d in trades['exit_date']]
            exit_points = X_embedded[exit_indices]

            colors_exit = ['green' if pnl > 0 else 'red' for pnl in trades['pnl']]

            fig.add_trace(go.Scatter3d(
                x=exit_points[:, 0],
                y=exit_points[:, 1],
                z=exit_points[:, 2],
                mode='markers',
                marker=dict(
                    size=10,
                    color=colors_exit,
                    symbol='x',
                    line=dict(color='black', width=2)
                ),
                text=[f"EXIT: {d.date()}<br>${p:.2f}<br>PnL: {pnl:+.2f}%" 
                      for d, p, pnl in zip(trades['exit_date'], 
                                          trades['exit_price'], 
                                          trades['pnl_pct'])],
                hoverinfo='text',
                name='Trade Exits'
            ))

            # Add trajectory lines for trades
            for i, trade in trades.iterrows():
                entry_idx = data.index.get_loc(trade['entry_date'])
                exit_idx = data.index.get_loc(trade['exit_date'])
                trajectory = X_embedded[entry_idx:exit_idx+1]

                fig.add_trace(go.Scatter3d(
                    x=trajectory[:, 0],
                    y=trajectory[:, 1],
                    z=trajectory[:, 2],
                    mode='lines',
                    line=dict(
                        color='yellow' if trade['pnl'] > 0 else 'orange',
                        width=4
                    ),
                    showlegend=False,
                    hoverinfo='skip'
                ))

        # Layout
        fig.update_layout(
            title=dict(
                text='3D Manifold Visualization of Market States',
                font=dict(size=20)
            ),
            scene=dict(
                xaxis=dict(title='Manifold Dim 1'),
                yaxis=dict(title='Manifold Dim 2'),
                zaxis=dict(title='Manifold Dim 3'),
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5)
                )
            ),
            width=1200,
            height=800,
            hovermode='closest'
        )

        # Save
        output_path = self.output_dir / filename
        fig.write_html(str(output_path))
        logger.info(f"Saved: {filename}")

        return fig

    def create_rqa_heatmap(self, data: pd.DataFrame, geodesic_dist: np.ndarray,
                          filename: str = 'rqa_heatmap.html'):
        """Create RQA recurrence plot heatmap."""
        logger.info("Creating RQA heatmap")

        # Sample for visualization (too large otherwise)
        sample_size = min(500, len(geodesic_dist))
        indices = np.linspace(0, len(geodesic_dist)-1, sample_size, dtype=int)

        dist_sample = geodesic_dist[np.ix_(indices, indices)]
        dates_sample = data.index[indices]

        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=dist_sample,
            x=[d.strftime('%Y-%m-%d') for d in dates_sample],
            y=[d.strftime('%Y-%m-%d') for d in dates_sample],
            colorscale='RdBu_r',
            colorbar=dict(title="Geodesic Distance"),
        ))

        fig.update_layout(
            title='Recurrence Plot: Geodesic Distance Matrix',
            xaxis_title='Time',
            yaxis_title='Time',
            width=1000,
            height=1000,
            xaxis=dict(tickangle=-45)
        )

        output_path = self.output_dir / filename
        fig.write_html(str(output_path))
        logger.info(f"Saved: {filename}")

        return fig

    def create_performance_dashboard(self, stats_train: Dict, stats_test: Dict,
                                    data_train: pd.DataFrame, data_test: pd.DataFrame,
                                    filename: str = 'performance_dashboard.html'):
        """Create comprehensive performance dashboard."""
        logger.info("Creating performance dashboard")

        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                'Equity Curve', 'Drawdown',
                'RQA Metrics Over Time', 'Trade Distribution',
                'Returns Distribution', 'Monthly Returns Heatmap'
            ),
            specs=[
                [{"secondary_y": False}, {"secondary_y": False}],
                [{"colspan": 2}, None],
                [{"secondary_y": False}, {"type": "heatmap"}]
            ],
            vertical_spacing=0.12,
            horizontal_spacing=0.1
        )

        # 1. Equity Curve
        equity_train = stats_train['equity_curve']
        equity_test = stats_test['equity_curve']

        dates_train = data_train.index[:len(equity_train)]
        dates_test = data_test.index[:len(equity_test)]

        fig.add_trace(
            go.Scatter(x=dates_train, y=equity_train, name='Train Equity',
                      line=dict(color='blue', width=2)),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=dates_test, y=equity_test, name='Test Equity',
                      line=dict(color='green', width=2)),
            row=1, col=1
        )

        # 2. Drawdown
        dd_train = stats_train['drawdown']
        dd_test = stats_test['drawdown']

        fig.add_trace(
            go.Scatter(x=dates_train, y=dd_train, name='Train DD',
                      fill='tozeroy', line=dict(color='red', width=1)),
            row=1, col=2
        )
        fig.add_trace(
            go.Scatter(x=dates_test, y=dd_test, name='Test DD',
                      fill='tozeroy', line=dict(color='darkred', width=1)),
            row=1, col=2
        )

        # 3. RQA Metrics
        for metric, color in [('rqa_TT', 'purple'), ('rqa_LAM', 'orange'), 
                             ('rqa_DET', 'cyan')]:
            fig.add_trace(
                go.Scatter(x=data_train.index, y=data_train[metric], 
                          name=metric, line=dict(color=color, width=1)),
                row=2, col=1
            )

        # 4. Trade Distribution
        trades_all = pd.concat([stats_train['trades'], stats_test['trades']])
        if len(trades_all) > 0:
            fig.add_trace(
                go.Histogram(x=trades_all['pnl_pct'], nbinsx=20, name='Trade Returns',
                           marker=dict(color='lightblue', line=dict(color='black', width=1))),
                row=3, col=1
            )

        # 5. Monthly Returns Heatmap
        returns_train = pd.Series(stats_train['returns'], 
                                 index=dates_train[1:])
        monthly_returns = returns_train.resample('M').apply(lambda x: (1 + x).prod() - 1) * 100

        if len(monthly_returns) > 0:
            monthly_matrix = monthly_returns.groupby([monthly_returns.index.year, 
                                                      monthly_returns.index.month]).first().unstack()

            fig.add_trace(
                go.Heatmap(
                    z=monthly_matrix.values,
                    x=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                       'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
                    y=monthly_matrix.index,
                    colorscale='RdYlGn',
                    zmid=0,
                    text=monthly_matrix.values,
                    texttemplate='%{text:.1f}%',
                    colorbar=dict(title="Return %")
                ),
                row=3, col=2
            )

        # Update layout
        fig.update_layout(
            title_text="Performance Dashboard",
            title_font_size=24,
            height=1400,
            width=1600,
            showlegend=True
        )

        # Save
        output_path = self.output_dir / filename
        fig.write_html(str(output_path))
        logger.info(f"Saved: {filename}")

        return fig

    def create_trade_analysis(self, trades: pd.DataFrame, data: pd.DataFrame,
                            filename: str = 'trade_analysis.html'):
        """Create detailed trade analysis visualization."""
        logger.info("Creating trade analysis")

        if len(trades) == 0:
            logger.warning("No trades to visualize")
            return None

        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'Cumulative PnL', 'Trade Duration vs Return',
                'Entry Conditions Scatter', 'Profit Factor by Exit Reason'
            )
        )

        # 1. Cumulative PnL
        trades['cumulative_pnl'] = trades['pnl'].cumsum()
        fig.add_trace(
            go.Scatter(x=trades['exit_date'], y=trades['cumulative_pnl'],
                      mode='lines+markers', name='Cumulative PnL',
                      line=dict(color='green', width=3),
                      marker=dict(size=8)),
            row=1, col=1
        )

        # 2. Duration vs Return
        colors = ['green' if p > 0 else 'red' for p in trades['pnl']]
        fig.add_trace(
            go.Scatter(x=trades['duration_days'], y=trades['pnl_pct'],
                      mode='markers', name='Trades',
                      marker=dict(size=12, color=colors, 
                                line=dict(color='black', width=1)),
                      text=[f"Entry: {e.date()}<br>Exit: {x.date()}<br>PnL: {p:+.2f}%"
                           for e, x, p in zip(trades['entry_date'], 
                                             trades['exit_date'], 
                                             trades['pnl_pct'])],
                      hoverinfo='text'),
            row=1, col=2
        )

        # 3. Entry Conditions
        # Get TT and LAM at entry
        entry_conditions = []
        for _, trade in trades.iterrows():
            idx = data.index.get_loc(trade['entry_date'])
            entry_conditions.append({
                'TT': data.iloc[idx]['rqa_TT'],
                'LAM': data.iloc[idx]['rqa_LAM'],
                'pnl': trade['pnl_pct']
            })
        entry_df = pd.DataFrame(entry_conditions)

        colors = ['green' if p > 0 else 'red' for p in entry_df['pnl']]
        fig.add_trace(
            go.Scatter(x=entry_df['TT'], y=entry_df['LAM'],
                      mode='markers', name='Entry Conditions',
                      marker=dict(size=15, color=colors,
                                line=dict(color='black', width=1)),
                      text=[f"PnL: {p:+.2f}%" for p in entry_df['pnl']],
                      hoverinfo='text'),
            row=2, col=1
        )

        # 4. Exit Reasons
        exit_summary = trades.groupby('exit_reason').agg({
            'pnl': ['sum', 'count', 'mean']
        }).reset_index()
        exit_summary.columns = ['reason', 'total_pnl', 'count', 'avg_pnl']

        fig.add_trace(
            go.Bar(x=exit_summary['reason'], y=exit_summary['total_pnl'],
                  name='Total PnL by Exit Reason',
                  marker=dict(color=['green' if p > 0 else 'red' 
                                   for p in exit_summary['total_pnl']]),
                  text=[f"Count: {c}<br>Avg: ${a:.2f}" 
                       for c, a in zip(exit_summary['count'], 
                                      exit_summary['avg_pnl'])],
                  hoverinfo='text'),
            row=2, col=2
        )

        # Update layout
        fig.update_layout(
            title_text="Trade Analysis",
            title_font_size=20,
            height=1000,
            width=1600,
            showlegend=False
        )

        # Axis labels
        fig.update_xaxes(title_text="Date", row=1, col=1)
        fig.update_yaxes(title_text="Cumulative PnL ($)", row=1, col=1)
        fig.update_xaxes(title_text="Duration (days)", row=1, col=2)
        fig.update_yaxes(title_text="Return (%)", row=1, col=2)
        fig.update_xaxes(title_text="Trapping Time (TT)", row=2, col=1)
        fig.update_yaxes(title_text="Laminarity (LAM)", row=2, col=1)
        fig.update_xaxes(title_text="Exit Reason", row=2, col=2)
        fig.update_yaxes(title_text="Total PnL ($)", row=2, col=2)

        # Save
        output_path = self.output_dir / filename
        fig.write_html(str(output_path))
        logger.info(f"Saved: {filename}")

        return fig

    def create_static_summary(self, stats_train: Dict, stats_test: Dict,
                            config: TradingConfig,
                            filename: str = 'summary_report.png'):
        """Create static summary image for presentations."""
        logger.info("Creating static summary report")

        fig = plt.figure(figsize=(16, 10))
        gs = GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.3)

        # Title
        fig.suptitle('Geodesic RQA Trading System - Performance Summary', 
                    fontsize=20, fontweight='bold')

        # 1. Metrics Table
        ax1 = fig.add_subplot(gs[0, :])
        ax1.axis('off')

        metrics_data = [
            ['Metric', 'Train', 'Test'],
            ['Total Return', f"{stats_train['Total Return [%]']:.2f}%", 
             f"{stats_test['Total Return [%]']:.2f}%"],
            ['Annual Return', f"{stats_train['Annual Return [%]']:.2f}%", 
             f"{stats_test['Annual Return [%]']:.2f}%"],
            ['Sharpe Ratio', f"{stats_train['Sharpe Ratio']:.2f}", 
             f"{stats_test['Sharpe Ratio']:.2f}"],
            ['Max Drawdown', f"{stats_train['Max Drawdown [%]']:.2f}%", 
             f"{stats_test['Max Drawdown [%]']:.2f}%"],
            ['# Trades', f"{stats_train['Number of Trades']:.0f}", 
             f"{stats_test['Number of Trades']:.0f}"],
            ['Win Rate', f"{stats_train['Win Rate [%]']:.1f}%", 
             f"{stats_test['Win Rate [%]']:.1f}%"],
            ['Profit Factor', f"{stats_train['Profit Factor']:.2f}", 
             f"{stats_test['Profit Factor']:.2f}"],
        ]

        table = ax1.table(cellText=metrics_data, loc='center', 
                         cellLoc='center', bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2.5)

        # Header formatting
        for i in range(3):
            table[(0, i)].set_facecolor('#4CAF50')
            table[(0, i)].set_text_props(weight='bold', color='white')

        # 2. Equity Curves
        ax2 = fig.add_subplot(gs[1, :2])
        ax2.plot(stats_train['equity_curve'], label='Train', linewidth=2, color='blue')
        ax2.plot(range(len(stats_train['equity_curve']), 
                      len(stats_train['equity_curve']) + len(stats_test['equity_curve'])),
                stats_test['equity_curve'], label='Test', linewidth=2, color='green')
        ax2.axhline(100000, color='gray', linestyle='--', alpha=0.5, label='Initial')
        ax2.set_title('Equity Curve', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Portfolio Value ($)')
        ax2.legend()
        ax2.grid(alpha=0.3)

        # 3. Drawdown
        ax3 = fig.add_subplot(gs[1, 2])
        ax3.fill_between(range(len(stats_train['drawdown'])), 
                        stats_train['drawdown'], 0, alpha=0.5, color='red', label='Train')
        ax3.set_title('Drawdown', fontsize=14, fontweight='bold')
        ax3.set_ylabel('Drawdown (%)')
        ax3.legend()
        ax3.grid(alpha=0.3)

        # 4. Trade Distribution
        ax4 = fig.add_subplot(gs[2, 0])
        if len(stats_train['trades']) > 0:
            ax4.hist(stats_train['trades']['pnl_pct'], bins=15, 
                    alpha=0.7, color='blue', edgecolor='black')
            ax4.axvline(0, color='red', linestyle='--', linewidth=2)
            ax4.set_title('Trade Returns Distribution', fontsize=12, fontweight='bold')
            ax4.set_xlabel('Return (%)')
            ax4.set_ylabel('Frequency')
            ax4.grid(alpha=0.3)

        # 5. Win/Loss Breakdown
        ax5 = fig.add_subplot(gs[2, 1])
        trades_all = pd.concat([stats_train['trades'], stats_test['trades']])
        if len(trades_all) > 0:
            wins = len(trades_all[trades_all['pnl'] > 0])
            losses = len(trades_all[trades_all['pnl'] <= 0])
            ax5.pie([wins, losses], labels=['Wins', 'Losses'], autopct='%1.1f%%',
                   colors=['green', 'red'], startangle=90)
            ax5.set_title('Win/Loss Breakdown', fontsize=12, fontweight='bold')

        # 6. Config Summary
        ax6 = fig.add_subplot(gs[2, 2])
        ax6.axis('off')
        config_text = f"""
Configuration:
━━━━━━━━━━━━━━━
Ticker: {config.ticker}
Window: {config.rqa_window}
Neighbors: {config.n_neighbors}
Components: {config.n_components}

Position Size: {config.position_size*100:.0f}%
Stop Loss: {config.stop_loss*100:.0f}%
Commission: {config.commission*100:.2f}%

TT Entry: {config.tt_entry_percentile:.0f}%ile
TT Exit: {config.tt_exit_percentile:.0f}%ile
        """
        ax6.text(0.1, 0.5, config_text, fontsize=10, 
                verticalalignment='center', family='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        # Save
        output_path = self.output_dir / filename
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved: {filename}")

# TO BE CONTINUED - Part 3 next