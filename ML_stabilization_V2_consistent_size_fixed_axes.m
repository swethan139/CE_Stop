%% ════════════════════════════════════════════════════════════════════
%  ML LENGTH STABILIZATION ANALYSIS
%  Raw (Sgolay-smoothed) pipeline + Exponential-with-offset fit pipeline
%  + Left–right (L − R) difference analysis
%  Time axes displayed in hours post fertilisation (hpf)
%  Columns per somite: [E1-L E1-R E2-L E2-R E3-L E3-R]; rows = time
% ════════════════════════════════════════════════════════════════════
load("Multiview_analysis.mat")
dt        = 0.167;            % hr per frame
start_hpf = 11.5;             % hpf of frame 1
time      = 0:dt:dt*33;       % elapsed time (hr) — used for all fitting
winSize = 11;          % number of data points over which fitting will be done
slopeThreshold = 12.5; % um/hr

som3  = ML_length.som3;
som7  = ML_length.som7;
som10 = ML_length.som10;
som12 = ML_length.som12;
ML_l  = [som3 som7 som10 som12];
nTraj = size(ML_l,2);  % Number of trajectories

time     = time(:);   % ensure column vector
time_hpf = start_hpf + time;   % display axis (hpf)

% ── Somite formation frames (frame 1 = start_hpf) ───────────────────────
som_3_formation_frame  = [1 1 1 1 1 1];   % S-3 taken as formed at the first frame (11.5 hpf)
som_7_formation_frame  = [10 10 12 12 10 10];
som_10_formation_frame = [18 18 21 21 17 17];
som_12_formation_frame = [22 22 27 27 22 22 ];
formation_hpf = {start_hpf + (som_3_formation_frame  - 1)*dt, ...   % S-3: 11.5 hpf
                 start_hpf + (som_7_formation_frame  - 1)*dt, ...
                 start_hpf + (som_10_formation_frame - 1)*dt, ...
                 start_hpf + (som_12_formation_frame - 1)*dt};

% ── Pre-initialize variables: raw pipeline ──────────────────────────────
stabilizationIdx    = nan(1,nTraj);
stabilizationTime   = nan(1,nTraj);
stabilizationLength = nan(1,nTraj);

% ── Pre-initialize variables: exponential-fit pipeline ──────────────────
expStabilizationIdx    = nan(1,nTraj);
expStabilizationTime   = nan(1,nTraj);
expStabilizationLength = nan(1,nTraj);
expFitParams           = nan(nTraj,3);  % [a, b, c] for y = a*exp(b*t) + c

% ── Pre-initialize variables: goodness-of-fit ────────────────────────────
gofStats = struct('rsquare',    nan(nTraj,1), ...
                   'adjrsquare', nan(nTraj,1), ...
                   'rmse',       nan(nTraj,1), ...
                   'sse',        nan(nTraj,1), ...
                   'dfe',        nan(nTraj,1));

%% ── Main loop: compute both pipelines per trajectory ────────────────────
for j = 1:nTraj
    y   = ML_l(:,j);
    y_s = smoothdata(y,'sgolay',5);
    nWindows = length(y_s) - winSize + 1;
    slopes   = nan(nWindows,1);

    % ── Raw pipeline: slopes on Sgolay-smoothed data ─────────────────────
    for k = 1:nWindows
        idx = k:(k+winSize-1);
        mdl = fitlm(time(idx), y_s(idx));
        slopes(k) = mdl.Coefficients.Estimate(2);
    end

    for k = 1:nWindows
        if all(abs(slopes(k:end)) < slopeThreshold)
            centerIdx = k + floor(winSize/2);
            stabilizationIdx(j)    = centerIdx;
            stabilizationTime(j)   = time(centerIdx);
            stabilizationLength(j) = y(centerIdx);
            break
        end
    end

    % ── Exponential fit pipeline: y = a*exp(b*t) + c ─────────────────────
    try
        fo = fitoptions('Method','NonlinearLeastSquares', ...
                         'StartPoint',[max(y)-min(y), -0.1, min(y)], ...
                         'Lower',    [-Inf, -Inf, 0], ...
                         'Upper',    [ Inf,    0, Inf], ...
                         'MaxIter',  800, 'TolFun', 1e-8);
        ft = fittype('a*exp(b*x)+c','options',fo);
        [cf, gof] = fit(time, y, ft);

        a = cf.a;  b = cf.b;  c = cf.c;
        expFitParams(j,:) = [a, b, c];

        gofStats.rsquare(j)    = gof.rsquare;
        gofStats.adjrsquare(j) = gof.adjrsquare;
        gofStats.rmse(j)       = gof.rmse;
        gofStats.sse(j)        = gof.sse;
        gofStats.dfe(j)        = gof.dfe;

        expSlopes = nan(nWindows,1);
        for k = 1:nWindows
            idx   = k:(k+winSize-1);
            t_win = time(idx);
            y_exp = a*exp(b*t_win) + c;
            mdl2  = fitlm(t_win, y_exp);
            expSlopes(k) = mdl2.Coefficients.Estimate(2);
        end

        for k = 1:nWindows
            if all(abs(expSlopes(k:end)) < slopeThreshold)
                centerIdx = k + floor(winSize/2);
                expStabilizationIdx(j)    = centerIdx;
                expStabilizationTime(j)   = time(centerIdx);
                expStabilizationLength(j) = a*exp(b*time(centerIdx)) + c;
                break
            end
        end
    catch ME
        warning('Exp fit failed for trajectory %d: %s', j, ME.message);
    end
end

% ── Stabilization times expressed in hpf ────────────────────────────────
stabilizationTime_hpf    = start_hpf + stabilizationTime;
expStabilizationTime_hpf = start_hpf + expStabilizationTime;

%% ── Group definitions ────────────────────────────────────────────────────
groups     = {'Somite3','Somite7','Somite10','Somite12'};
groupEdges = {1:6, 7:12, 13:18, 19:24};

%% ── 95% CI of S-3 stabilisation time, all 6 somites, embryo as random effect ──
T  = stabilizationTime_hpf(1:6)';
Em = categorical([1 1 2 2 3 3]');               % embryo of each trajectory (edit if ordered differently)
ok = ~isnan(T);
lmeS3 = fitlme(table(T(ok), Em(ok), 'VariableNames', {'T','Embryo'}), 'T ~ 1 + (1|Embryo)');
ciS3  = coefCI(lmeS3);                          % 95% CI of the mean
fprintf('S-3 stabilisation time: %.2f hpf, 95%% CI [%.2f, %.2f] (n = %d somites, N = 3 embryos)\n', ...
        fixedEffects(lmeS3), ciS3(1), ciS3(2), nnz(ok));
%% ── Summary: average stabilization time, length, and fit quality ────────
fprintf('\n=== Stabilization summary ===\n');
fprintf('%-12s  %9s  %9s  %10s  %10s  %10s  %10s  %8s  %8s\n', ...
        'Group','Raw(hpf)','Exp(hpf)','RawLen(um)','ExpLen(um)','Form(hpf)','Delay(hr)','R^2','RMSE');
for g = 1:numel(groups)
    idx_g    = groupEdges{g};
    avgRaw    = mean(stabilizationTime_hpf(idx_g),   'omitnan');
    avgRawLen = mean(stabilizationLength(idx_g), 'omitnan');
    avgExp    = mean(expStabilizationTime_hpf(idx_g),   'omitnan');
    avgExpLen = mean(expStabilizationLength(idx_g), 'omitnan');
    avgForm   = mean(formation_hpf{g}, 'omitnan');
    avgDelay  = mean(stabilizationTime_hpf(idx_g) - formation_hpf{g}(:)', 'omitnan');
    avgR2     = mean(gofStats.rsquare(idx_g), 'omitnan');
    avgRMSE   = mean(gofStats.rmse(idx_g),    'omitnan');
    fprintf('%-12s  %9.2f  %9.2f  %10.1f  %10.1f  %10.2f  %10.2f  %8.4f  %8.3f\n', ...
            groups{g}, avgRaw, avgExp, avgRawLen, avgExpLen, avgForm, avgDelay, avgR2, avgRMSE);
end
fprintf('\n');

%% ── Per-trajectory fit table ─────────────────────────────────────────────
somiteNames = repelem({'Som3','Som7','Som10','Som12'}, 6);
trajNums    = repmat(1:6, 1, 4);
trajLabels  = strcat(somiteNames(:), '_', cellstr(num2str(trajNums(:),'%d')));
fitTable    = table(trajLabels(:), expFitParams(:,1), expFitParams(:,2), expFitParams(:,3), ...
                    gofStats.rsquare, gofStats.adjrsquare, gofStats.rmse, gofStats.sse, ...
                    'VariableNames', {'Trajectory','a','b','c','R2','AdjR2','RMSE','SSE'});
disp(fitTable);

%% ── Plots: raw pipeline (tiled) ─────────────────────────────────────────
somiteTiles = groupEdges;
tileTitles  = groups;

figure;
t = tiledlayout(4,1);
t.TileSpacing = 'compact';
t.Padding     = 'compact';
for g = 1:4
    ax = nexttile; hold(ax,'on'); grid(ax,'on');
    set(ax,'YLim',[40 200],'YTick',40:50:200);
    title(ax, tileTitles{g});
    for j = somiteTiles{g}
        y = ML_l(:,j);
        plot(ax, time_hpf, y, 'k', 'LineWidth',1)
        if ~isnan(stabilizationIdx(j))
            idx = stabilizationIdx(j);
            plot(ax, time_hpf(idx), y(idx), 'om','MarkerSize',8,'LineWidth',2)
        end
    end
end
sgtitle('Raw pipeline (Sgolay smoothing)');
set(gcf,'Color','w');

%% ── Plots: exponential-fit pipeline (tiled) ─────────────────────────────
figure;
te = tiledlayout(4,1);
te.TileSpacing = 'compact';
te.Padding     = 'compact';
for g = 1:4
    ax = nexttile; hold(ax,'on'); grid(ax,'on');
    set(ax,'YLim',[40 200],'YTick',40:50:200);
    title(ax, tileTitles{g});
    t_fine = linspace(time(1), time(end), 200)';
    for j = somiteTiles{g}
        y = ML_l(:,j);
        plot(ax, time_hpf, y, 'k', 'LineWidth',0.8)
        if ~any(isnan(expFitParams(j,:)))
            a = expFitParams(j,1); b = expFitParams(j,2); c = expFitParams(j,3);
            plot(ax, start_hpf + t_fine, a*exp(b*t_fine)+c, 'b--','LineWidth',1.2)
        end
        if ~isnan(expStabilizationIdx(j))
            idx = expStabilizationIdx(j);
            plot(ax, time_hpf(idx), ML_l(idx,j), 'or','MarkerSize',8,'LineWidth',2)
        end
    end
end
sgtitle('Exponential fit pipeline  (black=data, blue=fit, red circle=stabilization)');
set(gcf,'Color','w');

%% ── Comparison line plot: raw vs exp stabilization times ────────────────
colors     = {'#E69F00', '#56B4E9', '#009E73', '#CC79A7'};
markerSize = 8;

figure;
set(gcf,'Color','w','Position',[400 400 520 380]);
hold on;
for g = 1:4
    idx_g = groupEdges{g};
    for j = idx_g
        if ~isnan(stabilizationTime_hpf(j)) && ~isnan(expStabilizationTime_hpf(j))
            plot([1 2], [stabilizationTime_hpf(j) expStabilizationTime_hpf(j)], ...
                 '-', 'Color', [hex2rgb(colors{g}) 0.35], 'LineWidth', 0.9);
        end
    end
end
legendHandles = gobjects(1,4);
for g = 1:4
    idx_g = groupEdges{g};
    rgb   = hex2rgb(colors{g});
    scatter(ones(1,numel(idx_g)), stabilizationTime_hpf(idx_g), markerSize^2, ...
            'o','filled','MarkerFaceColor',rgb,'MarkerEdgeColor','k','LineWidth',0.8);
    scatter(2*ones(1,numel(idx_g)), expStabilizationTime_hpf(idx_g), markerSize^2, ...
            's','filled','MarkerFaceColor',rgb,'MarkerEdgeColor','k','LineWidth',0.8);
    legendHandles(g) = plot(nan, nan, '-o', 'Color', rgb, ...
                            'MarkerFaceColor', rgb, 'MarkerEdgeColor', 'k', ...
                            'LineWidth', 2, 'DisplayName', groups{g});
end
meanRaw = arrayfun(@(g) mean(stabilizationTime_hpf(groupEdges{g}),   'omitnan'), 1:4);
meanExp = arrayfun(@(g) mean(expStabilizationTime_hpf(groupEdges{g}),'omitnan'), 1:4);
for g = 1:4
    rgb = hex2rgb(colors{g});
    plot(1, meanRaw(g), 'o','MarkerSize',markerSize+4, ...
         'MarkerEdgeColor',rgb,'MarkerFaceColor','none','LineWidth',2.2);
    plot(2, meanExp(g), 's','MarkerSize',markerSize+4, ...
         'MarkerEdgeColor',rgb,'MarkerFaceColor','none','LineWidth',2.2);
    plot([1 2],[meanRaw(g) meanExp(g)],'-','Color',rgb,'LineWidth',2.2);
end
set(gca,'XTick',[1 2],'XTickLabel',{'Raw','Exponential fit'}, ...
        'XLim',[0.7 2.3],'Box','on','TickDir','out','FontSize',11);
title('Stabilization time: raw vs exponential fit','FontSize',13);
legend(legendHandles, groups, 'Location','best','FontSize',10);
hold off;

%% ════════════════════════════════════════════════════════════════════
%  ADDITIONAL FIGURES — styled per lab template
% ════════════════════════════════════════════════════════════════════

%% STYLE SETTINGS ─────────────────────────────────────────────────────
fontName   = 'Arial';
tickSize   = 18;
legendSize = 12;
figW       = 12;   % cm
figH       = 12;   % cm

% Fixed axes position — no labels so plot area can use more canvas
% [left bottom width height] in normalised figure units
% Top spacing is kept on every figure even where the legend was removed
axPos    = [0.10 0.08 0.82 0.70];

% Colorblind-safe palette
clrSom = [0.502 0.502 0.502;   % grey          — S-3
          0.000 0.447 0.698;   % blue          — S-7
          0.902 0.624 0.000;   % orange        — S-10
          0.000 0.620 0.451];  % bluish green  — S-12

somNames   = {'S-3','S-7','S-10','S-12'};
nSomGroups = 4;
jitterAmt  = 0.08;

%% ── Fig 1: Avg ML length over time ──────────────────────────────────────
fig1 = figure;
set(fig1, 'Units','centimeters', 'Position',[2 2 figW figH], 'Color','w');

meanByGroup = cell(1,nSomGroups);
hold on;
for g = 1:nSomGroups
    idx_g  = groupEdges{g};
    data_g = ML_l(:, idx_g);
    mn  = mean(data_g, 2, 'omitnan');
    sem = std(data_g, 0, 2, 'omitnan') ./ sqrt(sum(~isnan(data_g), 2));
    meanByGroup{g} = mn;
    xFill = [time_hpf; flipud(time_hpf)];
    yFill = [mn - sem; flipud(mn + sem)];
    fill(xFill, yFill, clrSom(g,:), 'FaceAlpha', 0.25, ...
         'EdgeColor', 'none', 'HandleVisibility', 'off');
    plot(time_hpf, mn, '-', 'Color', clrSom(g,:), 'LineWidth', 1.8, ...
         'DisplayName', somNames{g});
end

% ── Mean somite formation time: dropline from curve to x-axis ───────────
yl = ylim; ylim(yl);
for g = 2:nSomGroups
    tForm = mean(formation_hpf{g}, 'omitnan');
    yForm = interp1(time_hpf, meanByGroup{g}, tForm);
    plot([tForm tForm], [yl(1) yForm], '--', 'Color', clrSom(g,:), ...
         'LineWidth', 1.2, 'HandleVisibility', 'off');
end

styleAxes(fontName, tickSize);
xlim([time_hpf(1) time_hpf(end)]);
xTicksHpf = start_hpf:1:time_hpf(end);
xticks(xTicksHpf);
xticklabels(compose('%.1f', xTicksHpf));
hold off;

% Apply fixed axes size, then place the legend inside the axes (north-east)
fig1.CurrentAxes.Position = axPos;
lg1 = legend('Location','northeast','FontName',fontName,'FontSize',legendSize);
lg1.Box = 'on';
lg1.EdgeColor = [0 0 0];  lg1.LineWidth = 1.5;   % match axes outline
fig1.CurrentAxes.Position = axPos;               % keep axes size fixed

%% ── Fig 2: Box plot — stabilization TIME (hpf) ──────────────────────────
fig2 = figure;
set(fig2, 'Units','centimeters', 'Position',[2 2 figW figH], 'Color','w');

allTimeData    = [];
timeGroupVec   = [];
rawTimeByGroup = cell(1,nSomGroups);
for g = 1:nSomGroups
    d = stabilizationTime_hpf(groupEdges{g})';
    d = d(~isnan(d));
    rawTimeByGroup{g} = d;
    allTimeData  = [allTimeData;  d];
    timeGroupVec = [timeGroupVec; g*ones(numel(d),1)];
end
bp = boxplot(allTimeData, timeGroupVec, 'Labels', somNames, ...
             'Colors', clrSom, 'Symbol', '', 'Widths', 0.5);
set(bp, 'LineWidth', 1.5);
set(findobj(gca,'Tag','Median'), 'LineWidth', 2.5);
boxes = findobj(gca, 'Tag', 'Box');
for k = 1:length(boxes)
    idx = length(boxes) - k + 1;
    patch(get(boxes(k),'XData'), get(boxes(k),'YData'), ...
          clrSom(idx,:), 'FaceAlpha', 0.3, 'EdgeColor', clrSom(idx,:), 'LineWidth', 1.5);
end
hold on;
for g = 1:nSomGroups
    d    = rawTimeByGroup{g};
    xJit = g + (rand(numel(d),1) - 0.5) * 2 * jitterAmt;
    plot(xJit, d, 'o', 'Color', clrSom(g,:), 'MarkerFaceColor', clrSom(g,:), ...
         'MarkerSize', 6, 'MarkerEdgeColor', 'w', 'LineWidth', 0.5, ...
         'HandleVisibility', 'off');
end
for g = 1:nSomGroups
    plot(g, mean(rawTimeByGroup{g},'omitnan'), 'd', ...
         'MarkerFaceColor', clrSom(g,:), 'MarkerEdgeColor', [0.15 0.15 0.15], ...
         'MarkerSize', 10, 'LineWidth', 1, 'HandleVisibility', 'off');
end
hold off;
styleAxes(fontName, tickSize);

fig2.CurrentAxes.Position = axPos;

%% ── Fig 3: Box plot — stabilization LENGTH ───────────────────────────────
fig3 = figure;
set(fig3, 'Units','centimeters', 'Position',[2 2 figW figH], 'Color','w');

allLenData    = [];
lenGroupVec   = [];
rawLenByGroup = cell(1,nSomGroups);
for g = 1:nSomGroups
    d = stabilizationLength(groupEdges{g})';
    d = d(~isnan(d));
    rawLenByGroup{g} = d;
    allLenData  = [allLenData;  d];
    lenGroupVec = [lenGroupVec; g*ones(numel(d),1)];
end
bp = boxplot(allLenData, lenGroupVec, 'Labels', somNames, ...
             'Colors', clrSom, 'Symbol', '', 'Widths', 0.5);
set(bp, 'LineWidth', 1.5);
set(findobj(gca,'Tag','Median'), 'LineWidth', 2.5);
boxes = findobj(gca, 'Tag', 'Box');
for k = 1:length(boxes)
    idx = length(boxes) - k + 1;
    patch(get(boxes(k),'XData'), get(boxes(k),'YData'), ...
          clrSom(idx,:), 'FaceAlpha', 0.3, 'EdgeColor', clrSom(idx,:), 'LineWidth', 1.5);
end
hold on;
for g = 1:nSomGroups
    d    = rawLenByGroup{g};
    xJit = g + (rand(numel(d),1) - 0.5) * 2 * jitterAmt;
    plot(xJit, d, 'o', 'Color', clrSom(g,:), 'MarkerFaceColor', clrSom(g,:), ...
         'MarkerSize', 6, 'MarkerEdgeColor', 'w', 'LineWidth', 0.5, ...
         'HandleVisibility', 'off');
end
for g = 1:nSomGroups
    plot(g, mean(rawLenByGroup{g},'omitnan'), 'd', ...
         'MarkerFaceColor', clrSom(g,:), 'MarkerEdgeColor', [0.15 0.15 0.15], ...
         'MarkerSize', 8, 'LineWidth', 1, 'HandleVisibility', 'off');
end
hold off;
styleAxes(fontName, tickSize);

fig3.CurrentAxes.Position = axPos;

%% ── Formation-to-stabilisation delay (S-3, S-7, S-10, S-12) ──────────────
% delay = stabilisation time (raw pipeline) − somite formation time, per trajectory
formAll     = [formation_hpf{:}];                  % 1 × nTraj
delayHr     = stabilizationTime_hpf - formAll;     % hr
delayGroups = 1:nSomGroups;                        % S-3, S-7, S-10, S-12
delayMean   = nan(1,numel(delayGroups));
delaySEM    = nan(1,numel(delayGroups));

fprintf('\n=== Formation-to-stabilisation delay (hr) ===\n');
for gi = 1:numel(delayGroups)
    g = delayGroups(gi);
    d = delayHr(groupEdges{g});
    delayMean(gi) = mean(d, 'omitnan');
    delaySEM(gi)  = std(d, 'omitnan') / sqrt(sum(~isnan(d)));
    fprintf('%-5s  individual: %s  |  mean ± SEM = %.2f ± %.2f (n = %d)\n', ...
            somNames{g}, sprintf('%6.2f', d), delayMean(gi), delaySEM(gi), sum(~isnan(d)));
end
fprintf('\n');

%% ── Fig 4: Box plot — formation-to-stabilisation delay ─────────────────
fig4 = figure;
set(fig4, 'Units','centimeters', 'Position',[2 2 figW figH], 'Color','w');

allDelayData    = [];
delayGroupVec   = [];
delayByGroup    = cell(1,numel(delayGroups));
for gi = 1:numel(delayGroups)
    g = delayGroups(gi);
    d = delayHr(groupEdges{g})';
    d = d(~isnan(d));
    delayByGroup{gi} = d;
    allDelayData  = [allDelayData;  d];
    delayGroupVec = [delayGroupVec; gi*ones(numel(d),1)];
end
bp = boxplot(allDelayData, delayGroupVec, 'Labels', somNames(delayGroups), ...
             'Colors', clrSom(delayGroups,:), 'Symbol', '', 'Widths', 0.5);
set(bp, 'LineWidth', 1.5);
set(findobj(gca,'Tag','Median'), 'LineWidth', 2.5);
boxes = findobj(gca, 'Tag', 'Box');
for k = 1:length(boxes)
    idx = delayGroups(length(boxes) - k + 1);
    patch(get(boxes(k),'XData'), get(boxes(k),'YData'), ...
          clrSom(idx,:), 'FaceAlpha', 0.3, 'EdgeColor', clrSom(idx,:), 'LineWidth', 1.5);
end
hold on;
% Red dashed reference line at zero delay
yline(0, '--', 'Color', [0.85 0.1 0.1], 'LineWidth', 1.2, 'HandleVisibility', 'off');
for gi = 1:numel(delayGroups)
    d    = delayByGroup{gi};
    clr  = clrSom(delayGroups(gi),:);
    xJit = gi + (rand(numel(d),1) - 0.5) * 2 * jitterAmt;
    plot(xJit, d, 'o', 'Color', clr, 'MarkerFaceColor', clr, ...
         'MarkerSize', 6, 'MarkerEdgeColor', 'w', 'LineWidth', 0.5, ...
         'HandleVisibility', 'off');
end
for gi = 1:numel(delayGroups)
    plot(gi, mean(delayByGroup{gi},'omitnan'), 'd', ...
         'MarkerFaceColor', clrSom(delayGroups(gi),:), 'MarkerEdgeColor', [0.15 0.15 0.15], ...
         'MarkerSize', 8, 'LineWidth', 1, 'HandleVisibility', 'off');
end
hold off;
styleAxes(fontName, tickSize);

% Ensure the zero line is inside the visible range
yl = ylim;
ylim([min(yl(1), 0) max(yl(2), 0)]);

fig4.CurrentAxes.Position = axPos;

%% ── Left–right difference (L − R) ────────────────────────────────────────
% Columns within each somite: [E1-L E1-R E2-L E2-R E3-L E3-R]
nEmb    = 3;
nFrames = size(ML_l,1);
diffLR  = nan(nFrames, nEmb*nSomGroups);  % rows = time; cols = S-3 E1..E3, S-7 E1..E3, ...
diffTp  = nan(nEmb*nSomGroups, 3);        % cols = frame 0, stabilisation, last frame
diffSom = repelem(1:nSomGroups, nEmb)';   % somite group of each diffLR column / diffTp row
for g = 1:nSomGroups
    for e = 1:nEmb
        iL  = groupEdges{g}(2*e-1);
        iR  = groupEdges{g}(2*e);
        col = (g-1)*nEmb + e;
        diffLR(:,col) = abs(ML_l(:,iL) - ML_l(:,iR));
        % Stabilisation: each side taken at its own stabilisation frame
        diffTp(col,:) = [diffLR(1,col), ...
                         abs(stabilizationLength(iL) - stabilizationLength(iR)), ...
                         diffLR(end,col)];
    end
end

%% ── Fig 5: Box plot — L − R difference at frame 0 / stabilisation / last ─
fig5 = figure;
set(fig5, 'Units','centimeters', 'Position',[2 2 figW figH], 'Color','w');

tpNames   = {'11.5 hpf','Stabilisation','17 hpf'};
nTp       = numel(tpNames);
boxOffset = 0.2;
boxW      = 0.15;

allDiff = diffTp(:);
tpVec   = repelem((1:nTp)', nEmb*nSomGroups);
somVec  = repmat(diffSom, nTp, 1);
grpVec  = (tpVec-1)*nSomGroups + somVec;
keep    = ~isnan(allDiff);
allDiff = allDiff(keep);
grpVec  = grpVec(keep);

grpList = unique(grpVec);
grpSom  = mod(grpList-1, nSomGroups) + 1;
grpTp   = ceil(grpList / nSomGroups);
grpPos  = grpTp + (grpSom - (nSomGroups+1)/2) * boxOffset;

bp = boxplot(allDiff, grpVec, 'Positions', grpPos, ...
             'Colors', clrSom(grpSom,:), 'Symbol', '', 'Widths', boxW);
set(bp, 'LineWidth', 1.5);
set(findobj(gca,'Tag','Median'), 'LineWidth', 2.5);
boxes = findobj(gca, 'Tag', 'Box');
for k = 1:length(boxes)
    idx = grpSom(length(boxes) - k + 1);
    patch(get(boxes(k),'XData'), get(boxes(k),'YData'), ...
          clrSom(idx,:), 'FaceAlpha', 0.3, 'EdgeColor', clrSom(idx,:), 'LineWidth', 1.5);
end
hold on;
yline(0, ':', 'Color', [0.4 0.4 0.4], 'LineWidth', 0.8, 'HandleVisibility', 'off');
for k = 1:numel(grpList)
    d    = allDiff(grpVec == grpList(k));
    s    = grpSom(k);
    xJit = grpPos(k) + (rand(numel(d),1) - 0.5) * jitterAmt;
    plot(xJit, d, 'o', 'Color', clrSom(s,:), 'MarkerFaceColor', clrSom(s,:), ...
         'MarkerSize', 5, 'MarkerEdgeColor', 'w', 'LineWidth', 0.5, ...
         'HandleVisibility', 'off');
    plot(grpPos(k), mean(d,'omitnan'), 'd', ...
         'MarkerFaceColor', clrSom(s,:), 'MarkerEdgeColor', [0.15 0.15 0.15], ...
         'MarkerSize', 7, 'LineWidth', 1, 'HandleVisibility', 'off');
end
hold off;
styleAxes(fontName, tickSize);
set(gca, 'XTick', 1:nTp, 'XTickLabel', tpNames, 'XLim', [0.5 nTp+0.5]);
ylim([0 max(ylim)]);

fig5.CurrentAxes.Position = axPos;

%% ── Fig 6: Dot plot — L vs R difference in stabilisation TIME ───────────
% |stabilisation time (L) − stabilisation time (R)| for each somite pair
diffStabTime = nan(nEmb*nSomGroups, 1);   % same row order as diffTp
for g = 1:nSomGroups
    for e = 1:nEmb
        iL  = groupEdges{g}(2*e-1);
        iR  = groupEdges{g}(2*e);
        col = (g-1)*nEmb + e;
        diffStabTime(col) = abs(stabilizationTime_hpf(iL) - stabilizationTime_hpf(iR));
    end
end

stabTimeDiffMean = nan(1,nSomGroups);
stabTimeDiffSEM  = nan(1,nSomGroups);
fprintf('\n=== |L - R| difference in stabilisation time (hr) ===\n');
for g = 1:nSomGroups
    d = diffStabTime(diffSom == g);
    stabTimeDiffMean(g) = mean(d, 'omitnan');
    stabTimeDiffSEM(g)  = std(d, 'omitnan') / sqrt(sum(~isnan(d)));
    fprintf('%-5s  individual: %s  |  mean +/- SEM = %.2f +/- %.2f (n = %d)\n', ...
            somNames{g}, sprintf('%6.2f', d), stabTimeDiffMean(g), stabTimeDiffSEM(g), sum(~isnan(d)));
end
fprintf('\n');

fig6 = figure;
set(fig6, 'Units','centimeters', 'Position',[2 2 figW figH], 'Color','w');
hold on;
for g = 1:nSomGroups
    d   = diffStabTime(diffSom == g);
    clr = clrSom(g,:);
    plot([g-0.22 g+0.22], [stabTimeDiffMean(g) stabTimeDiffMean(g)], '-', ...
         'Color', clr, 'LineWidth', 2.5);
    errorbar(g, stabTimeDiffMean(g), stabTimeDiffSEM(g), 'LineStyle', 'none', ...
             'Color', clr, 'LineWidth', 1.5, 'CapSize', 12);
    xJit = g + (rand(numel(d),1) - 0.5) * 2 * jitterAmt;
    plot(xJit, d, 'o', 'MarkerFaceColor', clr, ...
         'MarkerEdgeColor', 'w', 'MarkerSize', 8, 'LineWidth', 0.5);
end
hold off;
styleAxes(fontName, tickSize);
set(gca, 'XTick', 1:nSomGroups, 'XTickLabel', somNames, 'XLim', [0.5 nSomGroups+0.5]);
ylim([0 max(ylim)]);

fig6.CurrentAxes.Position = axPos;

%% ── Fig 7: Box plot — exponential-fit OFFSET (c) ────────────────────────
% c from y = a*exp(b*t) + c : the plateau the fit converges to
expOffset = expFitParams(:,3);

fprintf('\n=== Exponential-fit offset c (um) ===\n');
for g = 1:nSomGroups
    d = expOffset(groupEdges{g});
    fprintf('%-5s  mean +/- SEM = %.1f +/- %.1f (n = %d)\n', somNames{g}, ...
            mean(d,'omitnan'), std(d,'omitnan')/sqrt(sum(~isnan(d))), sum(~isnan(d)));
end
fprintf('\n');

fig7 = figure;
set(fig7, 'Units','centimeters', 'Position',[2 2 figW figH], 'Color','w');

allOffData    = [];
offGroupVec   = [];
offByGroup    = cell(1,nSomGroups);
for g = 1:nSomGroups
    d = expOffset(groupEdges{g});
    d = d(~isnan(d));
    offByGroup{g} = d;
    allOffData  = [allOffData;  d];
    offGroupVec = [offGroupVec; g*ones(numel(d),1)];
end
bp = boxplot(allOffData, offGroupVec, 'Labels', somNames, ...
             'Colors', clrSom, 'Symbol', '', 'Widths', 0.5);
set(bp, 'LineWidth', 1.5);
set(findobj(gca,'Tag','Median'), 'LineWidth', 2.5);
boxes = findobj(gca, 'Tag', 'Box');
for k = 1:length(boxes)
    idx = length(boxes) - k + 1;
    patch(get(boxes(k),'XData'), get(boxes(k),'YData'), ...
          clrSom(idx,:), 'FaceAlpha', 0.3, 'EdgeColor', clrSom(idx,:), 'LineWidth', 1.5);
end
hold on;
for g = 1:nSomGroups
    d    = offByGroup{g};
    xJit = g + (rand(numel(d),1) - 0.5) * 2 * jitterAmt;
    plot(xJit, d, 'o', 'Color', clrSom(g,:), 'MarkerFaceColor', clrSom(g,:), ...
         'MarkerSize', 6, 'MarkerEdgeColor', 'w', 'LineWidth', 0.5, ...
         'HandleVisibility', 'off');
end
for g = 1:nSomGroups
    plot(g, mean(offByGroup{g},'omitnan'), 'd', ...
         'MarkerFaceColor', clrSom(g,:), 'MarkerEdgeColor', [0.15 0.15 0.15], ...
         'MarkerSize', 8, 'LineWidth', 1, 'HandleVisibility', 'off');
end
hold off;
styleAxes(fontName, tickSize);

fig7.CurrentAxes.Position = axPos;

%% ── Export ───────────────────────────────────────────────────────────────
[scriptDir, ~, ~] = fileparts(matlab.desktop.editor.getActiveFilename);
fprintf('Saving to: %s\n', scriptDir);

figs      = {fig1,                   fig2,                  fig3, ...
             fig4,                   fig5,                  fig6, ...
             fig7};
fileNames = {'01_avgMLlength_time',  '02_boxplot_stabTime', '03_boxplot_stabLength', ...
             '04_dotplot_formStabDelay', '05_boxplot_LRdiff', '06_dotplot_LRdiff_stabTime', ...
             '07_boxplot_expOffset'};

% ── Determine one common export geometry for all seven PDFs ─────────────
% The original axes in all seven figures have the same physical size.
% We keep that size fixed and use the largest required label/tick margins
% so every PDF has the same outer dimensions without the large 12 x 12 cm
% figure canvas.
exportGeom = getCommonExportGeometry(figs);

% Save this geometry so the slopegraph PDF gets the same plot area and canvas
save(fullfile(scriptDir, 'exportGeom_reference.mat'), 'exportGeom');
fprintf('Saved export geometry: %s\n', fullfile(scriptDir, 'exportGeom_reference.mat'));
fprintf('PDF canvas: %.2f x %.2f cm (plot area %.2f x %.2f cm)\n', ...
        exportGeom.paperW, exportGeom.paperH, exportGeom.plotW, exportGeom.plotH);

for i = 1:numel(figs)
    outPathPdf  = fullfile(scriptDir, [fileNames{i} '.pdf']);
    outPathTiff = fullfile(scriptDir, [fileNames{i} '.tif']);

    figure(figs{i});
    drawnow; pause(0.3);

    % ── Vector PDF: use the ORIGINAL axes/figure ──
    % No copyobj and no reconstruction of plotted graphics objects.
    fprintf('Exporting figure %d to: %s\n', i, outPathPdf);
    try
        exportAxesFixed(figs{i}.CurrentAxes, outPathPdf, exportGeom);
        fprintf('  -> SUCCESS (PDF): fig %d\n', i);
    catch ME
        fprintf('  -> PDF export FAILED: %s\n', ME.message);
    end

    % ── TIFF, 300 dpi ──
    fprintf('Exporting figure %d to: %s\n', i, outPathTiff);
    try
        print(figs{i}, outPathTiff, '-dtiff', '-r300');
        fprintf('  -> SUCCESS (TIFF): fig %d\n', i);
    catch ME3
        fprintf('  -> TIFF export FAILED: %s\n', ME3.message);
    end
end

% ── Plotted variables ─
save(fullfile(scriptDir, 'ML_stabilization_LRdiff.mat'), ...
     'time', 'time_hpf', 'ML_l', 'groups', 'groupEdges', 'somNames', 'formation_hpf', ...
     'stabilizationIdx', 'stabilizationTime_hpf', 'stabilizationLength', ...
     'expStabilizationIdx', 'expStabilizationTime_hpf', 'expStabilizationLength', ...
     'expFitParams', 'gofStats', 'meanByGroup', ...
     'delayHr', 'delayGroups', 'delayMean', 'delaySEM', ...
     'diffLR', 'diffTp', 'diffSom', 'tpNames', ...
     'diffStabTime', 'stabTimeDiffMean', 'stabTimeDiffSEM', ...
     'expOffset');

%% ── Helper functions ─────────────────────────────────────────────────────
function rgb = hex2rgb(h)
    h   = strrep(h,'#','');
    rgb = double([hex2dec(h(1:2)) hex2dec(h(3:4)) hex2dec(h(5:6))]) / 255;
end

function styleAxes(fontName, tickSize)
    ax = gca;
    ax.FontName      = fontName;
    ax.FontSize      = tickSize;
    ax.XLabel.String = '';
    ax.YLabel.String = '';

        % Match the gray axes used in the older figures
    ax.XColor        = [0 0 0];
    ax.YColor        = [0 0 0];


    ax.LineWidth     = 1.5;
    ax.Box           = 'on';
    ax.TickDir       = 'in';
end

function exportGeom = getCommonExportGeometry(figs)
% Measure the common physical axes size and the largest text/label inset.
% This function does not modify the figures permanently.

    n = numel(figs);
    posAll   = zeros(n,4);
    insetAll = zeros(n,4);

    for k = 1:n
        ax = figs{k}.CurrentAxes;
        drawnow;

        oldUnits = ax.Units;
        ax.Units = 'centimeters';
        posAll(k,:)   = ax.Position;
        insetAll(k,:) = ax.TightInset;
        ax.Units = oldUnits;
    end

    % All seven figures use the same axPos, but take the maximum defensively.
    exportGeom.plotW = max(posAll(:,3));
    exportGeom.plotH = max(posAll(:,4));

    % Use common margins so the PDF dimensions are identical.
    exportGeom.leftInset   = max(insetAll(:,1));
    exportGeom.bottomInset = max(insetAll(:,2));
    exportGeom.rightInset  = max(insetAll(:,3));
    exportGeom.topInset    = max(insetAll(:,4));

    % Small safety margin to prevent antialiased strokes/text touching the PDF edge.
    exportGeom.margin = 0.05; % cm

    exportGeom.paperW = exportGeom.plotW + ...
                        exportGeom.leftInset + exportGeom.rightInset + ...
                        2*exportGeom.margin;
    exportGeom.paperH = exportGeom.plotH + ...
                        exportGeom.bottomInset + exportGeom.topInset + ...
                        2*exportGeom.margin;
end

function exportAxesFixed(ax, outPath, geom)
% Export the ORIGINAL axes into a fixed-size vector PDF.
%
% The physical plot width/height and the PDF canvas are common across all
% seven figures. The original axes is used directly; no copyobj is used.
% All original figure/axes properties are restored after export.

    f = ancestor(ax,'figure');

    % Store original figure properties.
    oldFigUnits       = f.Units;
    oldFigPosition    = f.Position;
    oldPaperUnits     = f.PaperUnits;
    oldPaperSize      = f.PaperSize;
    oldPaperPosition  = f.PaperPosition;
    oldPaperMode      = f.PaperPositionMode;

    % Store original axes properties.
    oldAxUnits             = ax.Units;
    oldAxPosition          = ax.Position;
    oldActivePosition      = ax.ActivePositionProperty;
    oldBox                 = ax.Box;
    oldLayer               = ax.Layer;

    % Restore everything even if print throws an error.
    cleanupObj = onCleanup(@() restoreExportState(f, ax, ...
        oldFigUnits, oldFigPosition, oldPaperUnits, oldPaperSize, ...
        oldPaperPosition, oldPaperMode, oldAxUnits, oldAxPosition, ...
        oldActivePosition, oldBox, oldLayer));

    % ---------------------------------------------------------------
    % Fixed physical PDF canvas
    % ---------------------------------------------------------------
    f.Units = 'centimeters';
    f.Position = [1 1 geom.paperW geom.paperH];

    f.PaperUnits = 'centimeters';
    f.PaperSize = [geom.paperW geom.paperH];
    f.PaperPosition = [0 0 geom.paperW geom.paperH];
    f.PaperPositionMode = 'manual';

    % ---------------------------------------------------------------
    % Fixed physical plot rectangle
    % ---------------------------------------------------------------
    ax.Units = 'centimeters';
    ax.Position = [geom.margin + geom.leftInset, ...
                   geom.margin + geom.bottomInset, ...
                   geom.plotW, geom.plotH];

    % Keep MATLAB from changing the axes position because of labels/ticks.
    ax.ActivePositionProperty = 'position';
    ax.Box = 'on';
    ax.Layer = 'top';

    drawnow;

    % ---------------------------------------------------------------
    % Export the original figure as vector PDF
    % ---------------------------------------------------------------
    print(f, outPath, '-dpdf', '-painters');
end

function restoreExportState(f, ax, ...
    oldFigUnits, oldFigPosition, oldPaperUnits, oldPaperSize, ...
    oldPaperPosition, oldPaperMode, oldAxUnits, oldAxPosition, ...
    oldActivePosition, oldBox, oldLayer)
% Restore original figure and axes state after PDF export.

    try
        ax.Units = oldAxUnits;
        ax.Position = oldAxPosition;
        ax.ActivePositionProperty = oldActivePosition;
        ax.Box = oldBox;
        ax.Layer = oldLayer;
    catch
    end

    try
        f.Units = oldFigUnits;
        f.Position = oldFigPosition;
        f.PaperUnits = oldPaperUnits;
        f.PaperSize = oldPaperSize;
        f.PaperPosition = oldPaperPosition;
        f.PaperPositionMode = oldPaperMode;
    catch
    end
end