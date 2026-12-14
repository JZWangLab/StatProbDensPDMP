function out = check_four_state_threshold()
% Solve the four-state stationary equation from both natural endpoints.
% No toolbox required. Rates are stored by row, densities by column.
% out(k) contains data from both halves and the globally normalized moments.
  rc = 1/(3-sqrt(2));
  cases = [rc, 0; rc, 0.8; 1, 0.8; 0.5, 0.8];
  for k = 1:size(cases,1)
    r = cases(k,1); eta = cases(k,2);
    d = assemble(r,eta,1e-7,2e-10);
    finer = assemble(r,eta,1e-9,2e-12);
    assert(max(abs(d.moments-finer.moments)) < 2e-7);
    assert(max(abs(d.observed(:)-finer.observed(:))) < 2e-7);
    assert(max(abs(finer.observed(:)-finer.predicted(:))) < 2e-5);
    if eta == 0
      Q = rates(0,r,eta);
      B = Q'; B(end,:) = 1;
      modeMass = B\[0;0;0;1];
      centres = [0;0;1;-1];
      first = (eye(4)-Q')\(centres.*modeMass);
      exact = [modeMass; sum(first); centres'*first];
      assert(max(abs(exact-finer.moments)) < 2e-8);
    end
    fprintf('r=%.10f eta=%.1f e=%.10f p3(0)=%.10f\n',r,eta,finer.e,finer.trace);
    fprintf('  statistic (state 1,2), left  %.9f %.9f, right %.9f %.9f\n',finer.observed);
    fprintf('  mean=%.10f secondMoment=%.10f\n',finer.moments(5:6));
    fprintf('  Z mass at h=0.01: left %.10f right %.10f\n',finer.nearMass(1,:));
    fprintf('  Z mass at h=0.001: left %.10f right %.10f\n',finer.nearMass(2,:));
    out(k) = finer; %#ok<AGROW>
  end
end

function d = assemble(r,eta,cutoff,tol)
  off = [-1,1];
  e = r*(3-sqrt(2));
  halves = cell(1,2);
  moments = zeros(6,1);
  for k = 1:2
    h = half_solution(off(k),r,eta,cutoff,tol);
    % Fix the same crossing-state trace on both halves before normalization.
    h.scale = 1/h.states(end,3);
    assert(h.scale > 0 && abs(h.scale*h.states(end,4)+1) < 2e-8);
    halves{k} = h;
    moments = moments + h.scale*h.integrals;
  end
  mass = sum(moments(1:4));
  trace = 1/mass;
  H = r*[2,-1;-1,4]; v = [1;sqrt(2)-1]; P = v*v'/(v'*v);
  g0 = 2*r*trace*ones(2,1);
  for k = 1:2
    h = halves{k};
    p = h.scale*h.states(:,1:2)/mass;
    nearMass(:,k) = h.scale*h.nearMass/mass;
    if abs(e-1) < 1e-12
      % A log-distance difference removes the unknown side-dependent offset.
      observed(:,k) = (p(end,:)-p(end-1,:))'/log(h.radius(end-1)/h.radius(end));
      predicted(:,k) = P*g0;
    elseif e > 1
      observed(:,k) = p(end,:)';
      predicted(:,k) = (H-eye(2))\g0;
    else
      % Independent of the unknown amplitude: check ratios at the last radius.
      observed(:,k) = p(end,:)'/sum(p(end,:));
      predicted(:,k) = v/sum(v);
    end
  end
  d = struct('r',r,'eta',eta,'e',e,'trace',trace,'observed',observed,...
             'predicted',predicted,'moments',moments/mass,'nearMass',nearMass,'halves',{halves});
end

function h = half_solution(side,r,eta,cutoff,tol)
  if side == 1, endState = 3; else, endState = 4; end
  exponent = 3*r;
  U = -side/3*ones(4,1); U(endState) = side;
  % Leading endpoint p_end(s) = s^(exponent-1) with provisional amplitude 1.
  tail = zeros(6,1); tail(endState) = 1; tail(5:6) = [side;1];
  options = odeset('RelTol',tol,'AbsTol',tol*1e-2,'MaxStep',0.4);
  [~,edge] = ode45(@from_edge,[log(cutoff),log(0.5)],...
                   [U; tail*cutoff^exponent/exponent],options);
  flux = 0.5^exponent*edge(end,1:4)';
  initial = [flux(1:2)/(-side*0.5);flux(3:4);edge(end,5:end)'];
  radius = [0.5;1e-2;1e-3;1e-7;1e-11;1e-15;1e-19;1e-23;1e-27];
  [~,middle] = ode45(@to_centre,log(0.5./radius),initial,options);
  groupIntegral = sum(middle(:,5:6),2);
  h = struct('states',middle(:,1:4),'integrals',middle(end,5:end)',...
             'radius',radius,'nearMass',groupIntegral(end)-groupIntegral(2:3));

  function dy = from_edge(t,y)
    s = exp(t); x = side*(1-s);
    b = [-x;-x;1-x;-1-x]; b(endState) = side*s;
    scaled = (s./b).*y(1:4);
    dy = [-side*rates(x,r,eta)'*scaled-exponent*y(1:4);...
          integrands(x,s^exponent*scaled)];
  end
  function dy = to_centre(t,y)
    s = 0.5*exp(-t); x = side*s;
    p = [y(1:2); y(3)/(1-x); y(4)/(-1-x)];
    change = rates(x,r,eta)'*p;
    dy = [y(1:2)+change(1:2);-x*change(3:4);integrands(x,s*p)];
  end
end

function val = integrands(x,weightedP)
  total = sum(weightedP);
  val = [weightedP; x*total; x*x*total];
end

function Q = rates(x,r,eta)
  Q = r*[0,1,exp(eta*x)/2,0.5;1,0,1,2;1,1,0,1;1,1,1,0];
  Q = Q-diag(sum(Q,2));
end
